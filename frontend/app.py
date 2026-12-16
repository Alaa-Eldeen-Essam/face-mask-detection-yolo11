import inspect

import requests
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw

IMAGE_TYPES = ["jpg", "jpeg", "png"]
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv"]

IMAGE_DISPLAY_KWARGS = (
    {"use_container_width": True}
    if "use_container_width" in inspect.signature(st.image).parameters
    else {"use_column_width": True}
    if "use_column_width" in inspect.signature(st.image).parameters
    else {}
)

st.set_page_config(page_title="Face Mask Detector", layout="centered")
st.markdown("""
<style>
.result-box   { border-radius:10px; padding:18px 22px; margin-top:10px; font-size:15px; }
.with-mask    { background:#e8f5e9; border-left:5px solid #43a047; color:#1b5e20; }
.without-mask { background:#ffebee; border-left:5px solid #e53935; color:#b71c1c; }
.model-title  { font-size:14px; font-weight:600; color:#555; margin-bottom:4px; }
.label-big    { font-size:22px; font-weight:700; }
.conf-text    { font-size:14px; margin-top:4px; }
.det-row      { display:flex; justify-content:space-between; padding:4px 0;
                border-bottom:1px solid #eee; font-size:14px; }
</style>
""", unsafe_allow_html=True)

# ── Session state defaults ─────────────────────────────────────────────────────
for k, v in [("stream_id", None), ("stream_url", None), ("stream_sig", None)]:
    st.session_state.setdefault(k, v)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Settings")
    api_url      = st.text_input("API Base URL", value="http://localhost:8000")
    model_choice = st.radio("Model", ["MobileNetV2", "YOLO"], index=0)
    endpoint     = f"{api_url}/predict/{'mobilenet' if model_choice == 'MobileNetV2' else 'yolo'}"
    st.markdown("---"); st.markdown("**Endpoint**"); st.code(endpoint)
    st.markdown("---")
    if st.button("Check API Health"):
        try:
            r = requests.get(f"{api_url}/health", timeout=5)
            if r.ok:
                st.success("API is healthy.")
                st.json(r.json())
            else:
                st.error(f"Status {r.status_code}")
        except requests.exceptions.RequestException as e:
            st.error(f"Cannot reach API:\n{e}")
    st.markdown("---"); st.markdown("**Model notes**")
    st.info("Classification supports images only." if model_choice == "MobileNetV2" else "YOLO supports images and progressive video playback.")


# ── Helpers ────────────────────────────────────────────────────────────────────
def clear_stream(stop=False):
    if stop and st.session_state.stream_id:
        try: requests.post(f"{api_url}/stream/yolo-video/{st.session_state.stream_id}/stop", timeout=10)
        except requests.RequestException: pass
    st.session_state.stream_id = st.session_state.stream_url = st.session_state.stream_sig = None

def api_post(url, files, timeout=60):
    try:
        resp = requests.post(url, files=files, timeout=timeout); resp.raise_for_status(); return resp.json()
    except requests.exceptions.ConnectionError: st.error("Could not connect to the API."); st.stop()
    except requests.exceptions.HTTPError as err: st.error(f"API error: {err}");          st.stop()
    except (requests.RequestException, ValueError) as err: st.error(f"Unexpected error: {err}"); st.stop()


def show_image(container, img):
    container.image(img, **IMAGE_DISPLAY_KWARGS)


# ── Main ───────────────────────────────────────────────────────────────────────
st.title("Face Mask Detector")
st.caption("Upload an image or a video and run inference from the sidebar model.")

allowed = IMAGE_TYPES + (VIDEO_TYPES if model_choice == "YOLO" else [])
uploaded = st.file_uploader("Choose an image" if model_choice == "MobileNetV2" else "Choose an image or video", type=allowed)

if not uploaded:
    clear_stream(stop=True)
    st.info("Upload an image or video to get started.")
    st.stop()

uploaded.seek(0)
file_bytes = uploaded.read()
is_video   = uploaded.name.lower().endswith(tuple(f".{e}" for e in VIDEO_TYPES))
file_sig   = (uploaded.name, len(file_bytes))

if model_choice == "MobileNetV2" and is_video:
    st.error("MobileNetV2 supports images only."); st.stop()

# ── Video branch ───────────────────────────────────────────────────────────────
if is_video:
    if st.session_state.stream_sig and st.session_state.stream_sig != file_sig:
        clear_stream(stop=True)

    st.subheader("Video Preview"); st.video(file_bytes); st.caption(uploaded.name)
    c1, c2 = st.columns(2)
    start = c1.button("Start Annotated Playback", type="primary")
    stop_clicked = c2.button("Stop Playback")

    if start:
        clear_stream(stop=True)
        data = api_post(f"{api_url}/stream/yolo-video",
                        {"file": (uploaded.name, file_bytes, uploaded.type or "video/mp4")})
        st.session_state.stream_id  = data["stream_id"]
        st.session_state.stream_url = f"{api_url}{data['stream_url']}"
        st.session_state.stream_sig = file_sig
        st.rerun()

    if stop_clicked:
        clear_stream(stop=True); st.rerun()

    if st.session_state.stream_id and st.session_state.stream_sig == file_sig:
        st.subheader("Annotated Playback")
        components.html(f"""
        <div style="border:1px solid #d9d9d9;border-radius:12px;overflow:hidden;">
            <img src="{st.session_state.stream_url}" style="display:block;width:100%;height:auto;" alt="YOLO stream"/>
        </div>""", height=520)
        st.caption("Playback is silent. Use Stop Playback to end the stream.")
    else:
        st.info("Start annotated playback to stream bounding boxes frame by frame.")

# ── Image branch ───────────────────────────────────────────────────────────────
else:
    col_img, col_res = st.columns([1, 1.2], gap="large")

    with col_img:
        st.subheader("Image Preview")
        image = Image.open(uploaded).convert("RGB")
        placeholder = st.empty(); show_image(placeholder, image)
        st.caption(f"{uploaded.name} | {image.size[0]}x{image.size[1]} px")

    with col_res:
        st.subheader("Prediction")
        data = api_post(endpoint, {"file": (uploaded.name, file_bytes, uploaded.type or "image/jpeg")}, timeout=30)

        if model_choice == "MobileNetV2":
            label = data["label"]; conf = data["confidence"]; probs = data["probability"]
            css   = "with-mask" if label == "With Mask" else "without-mask"
            icon  = "[OK]" if label == "With Mask" else "[NO]"
            st.markdown(f"""
            <div class="result-box {css}">
                <div class="model-title">MobileNetV2</div>
                <div class="label-big">{icon} {label}</div>
                <div class="conf-text">Confidence: <b>{conf}%</b></div>
            </div>""", unsafe_allow_html=True)
            st.markdown("**Class probabilities**")
            st.progress(probs["With Mask"]/100,    text=f"With Mask — {probs['With Mask']}%")
            st.progress(probs["Without Mask"]/100, text=f"Without Mask — {probs['Without Mask']}%")

        else:
            total, with_mask, without_mask = data["total"], data["with_mask"], data["without_mask"]
            if total == 0:
                st.warning("No faces detected. Try a clearer or closer image.")
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Faces", total); c2.metric("With Mask", with_mask); c3.metric("Without Mask", without_mask)
                st.markdown("---")

                draw = ImageDraw.Draw(image)
                colors = {"With Mask": "#43a047", "Without Mask": "#e53935"}
                for det in data["detections"]:
                    x1, y1, x2, y2 = det["box"]; color = colors.get(det["label"], "yellow")
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                    draw.rectangle([x1, y1-18, x1+120, y1], fill=color)
                    draw.text((x1+3, y1-16), f"{det['label']} {det['confidence']}%", fill="white")
                show_image(placeholder, image)

                st.markdown("**Detections**")
                for i, det in enumerate(data["detections"]):
                    icon = "[OK]" if det["label"] == "With Mask" else "[NO]"
                    st.markdown(f'<div class="det-row"><span>#{i+1} {icon} {det["label"]}</span>'
                                f'<span><b>{det["confidence"]}%</b></span></div>', unsafe_allow_html=True)
