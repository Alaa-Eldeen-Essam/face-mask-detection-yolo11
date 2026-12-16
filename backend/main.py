import io, shutil, tempfile, time
from pathlib import Path
from threading import Event, Lock
from typing import List
from uuid import uuid4

import cv2, numpy as np, tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image
from pydantic import BaseModel
from ultralytics import YOLO

app = FastAPI(title="Face Mask Detector", version="2.1")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BASE_DIR   = Path(__file__).resolve().parent
MODEL_DIR  = BASE_DIR / "models"
IMG_SIZE   = 224
YOLO_CONF  = 0.25
YOLO_IOU   = 0.45
FALLBACK_FPS = 12
CLASS_MAP  = {0: "With Mask", 1: "Without Mask"}
VIDEO_MIME = {"video/mp4","video/quicktime","video/x-msvideo","video/x-matroska","application/octet-stream"}
VIDEO_EXT  = {".mp4", ".mov", ".avi", ".mkv"}

SESSIONS: dict = {}
LOCK = Lock()


# ── Pydantic models ──────────────────────────────────────────────────────────
class MobileNetResponse(BaseModel):
    model: str; label: str; confidence: float; probability: dict[str, float]

class YOLODetection(BaseModel):
    label: str; confidence: float; box: List[float]

class YOLOResponse(BaseModel):
    model: str; total: int; with_mask: int; without_mask: int
    detections: List[YOLODetection]

class StreamSessionResponse(BaseModel):
    stream_id: str; stream_url: str


# ── Validators ───────────────────────────────────────────────────────────────
def check_image(f: UploadFile):
    if f.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(400, "Only JPEG/PNG images are supported.")

def check_video(f: UploadFile):
    if f.content_type not in VIDEO_MIME and Path(f.filename or "").suffix.lower() not in VIDEO_EXT:
        raise HTTPException(400, "Only MP4/MOV/AVI/MKV videos are supported.")


# ── Inference helpers ─────────────────────────────────────────────────────────
def run_mobilenet(data: bytes) -> MobileNetResponse:
    img = np.expand_dims(np.array(Image.open(io.BytesIO(data)).convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0, 0)
    p_no = float(mobilenet.predict(img, verbose=0)[0][0])
    p_yes = 1.0 - p_no
    label = "Without Mask" if p_no >= 0.5 else "With Mask"
    conf  = p_no if label == "Without Mask" else p_yes
    return MobileNetResponse(model="MobileNetV2", label=label, confidence=round(conf*100,2),
                             probability={"With Mask": round(p_yes*100,2), "Without Mask": round(p_no*100,2)})

def run_yolo(data: bytes) -> YOLOResponse:
    results = yolo_model.predict(source=Image.open(io.BytesIO(data)).convert("RGB"),
                                 conf=YOLO_CONF, iou=YOLO_IOU, verbose=False)
    detections, with_mask, without_mask = [], 0, 0
    for box in (results[0].boxes or []):
        label = CLASS_MAP.get(int(box.cls[0]), "Unknown")
        conf  = round(float(box.conf[0]) * 100, 2)
        coords = [round(float(v), 1) for v in box.xyxy[0]]
        detections.append(YOLODetection(label=label, confidence=conf, box=coords))
        with_mask    += label == "With Mask"
        without_mask += label == "Without Mask"
    return YOLOResponse(model="YOLO11", total=len(detections),
                        with_mask=with_mask, without_mask=without_mask, detections=detections)


# ── Stream helpers ─────────────────────────────────────────────────────────────
def new_session(data: bytes, filename: str) -> str:
    work_dir = Path(tempfile.mkdtemp(prefix="yolo_video_"))
    (work_dir / filename).write_bytes(data)
    sid = uuid4().hex
    with LOCK:
        SESSIONS[sid] = {"work_dir": work_dir, "input_path": work_dir / filename,
                         "stop_event": Event(), "active": False}
    return sid

def drop_session(sid: str):
    with LOCK:
        s = SESSIONS.pop(sid, None)
    if s:
        shutil.rmtree(s["work_dir"], ignore_errors=True)

def frame_generator(sid: str, cap, stop: Event, delay: float):
    boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    try:
        while not stop.is_set():
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            annotated = yolo_model.predict(source=frame, conf=YOLO_CONF, iou=YOLO_IOU, verbose=False)[0].plot()
            ok2, buf = cv2.imencode(".jpg", annotated)
            if ok2:
                yield boundary + buf.tobytes() + b"\r\n"
            elapsed = time.perf_counter() - t0
            if elapsed < delay:
                time.sleep(delay - elapsed)
    finally:
        cap.release()
        drop_session(sid)


# ── Load models ───────────────────────────────────────────────────────────────
print("Loading MobileNetV2...")
for _p in (MODEL_DIR/"mobilenetv2_mask.h5", MODEL_DIR/"mobilenetv2_mask.keras"):
    if _p.exists():
        mobilenet = tf.keras.models.load_model(str(_p)); mobilenet_name = _p.name; break
else:
    raise FileNotFoundError(f"No MobileNetV2 model found in {MODEL_DIR}")

print("Loading YOLO...")
if not (MODEL_DIR/"yolo_11_new_3.pt").exists():
    raise FileNotFoundError("YOLO model not found")
yolo_model = YOLO(str(MODEL_DIR/"yolo_11_new_3.pt")); yolo_name = "yolo_11_new_3.pt"
print("All models ready.")


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/")
def root(): return {"status": "ok", "message": "Face Mask Detection API is running."}

@app.get("/health")
def health():
    return {"status": "healthy", "models_loaded": ["MobileNetV2", "YOLO11"],
            "model_files": {"mobilenet": mobilenet_name, "yolo": yolo_name},
            "video_inference": True, "video_streaming": True}

@app.post("/predict/mobilenet", response_model=MobileNetResponse)
async def predict_mobilenet(file: UploadFile = File(...)):
    check_image(file); return run_mobilenet(await file.read())

@app.post("/predict/yolo", response_model=YOLOResponse)
async def predict_yolo(file: UploadFile = File(...)):
    check_image(file); return run_yolo(await file.read())

@app.post("/stream/yolo-video", response_model=StreamSessionResponse)
async def create_stream(file: UploadFile = File(...)):
    check_video(file)
    sid = new_session(await file.read(), Path(file.filename or "video.mp4").name)
    return StreamSessionResponse(stream_id=sid, stream_url=f"/stream/yolo-video/{sid}")

@app.get("/stream/yolo-video/{sid}")
async def get_stream(sid: str):
    s = SESSIONS.get(sid)
    if not s:       raise HTTPException(404, "Stream session not found.")
    if s["active"]: raise HTTPException(409, "Stream session already in use.")
    cap = cv2.VideoCapture(str(s["input_path"]))
    if not cap.isOpened():
        drop_session(sid); raise HTTPException(400, "Could not open video.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    s["active"] = True
    return StreamingResponse(frame_generator(sid, cap, s["stop_event"], 1/fps if fps > 0 else 1/FALLBACK_FPS),
                             media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/stream/yolo-video/{sid}/stop")
async def stop_stream(sid: str):
    s = SESSIONS.get(sid)
    if not s: return {"status": "already_stopped"}
    s["stop_event"].set()
    if not s["active"]: drop_session(sid)
    return {"status": "stopping"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)