import os
import tempfile

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL = "dima806/deepfake_vs_real_image_detection"
REAL_T, FAKE_T = 0.30, 0.70      # below / above these the verdict is Real / Fake
TARGET_RATIO = 0.42              # median face width / image width in the benchmark
ALREADY_FRAMED = 0.35            # faces at least this wide are used as-is
MAX_VIDEO_SECONDS = 60
Image.MAX_IMAGE_PIXELS = 50_000_000

st.set_page_config(page_title="Deepfake Detector", layout="wide")

CSS = """
<style>
.block-container { max-width: 1100px; padding-top: 2.2rem; padding-bottom: 3rem; }
footer { visibility: hidden; }
.app-title { font-size: 2.1rem; font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.1rem; }
.app-sub { font-size: 1.02rem; opacity: 0.7; margin-bottom: 1.4rem; }
.card { border: 1px solid rgba(128,128,128,0.28); border-left-width: 6px; border-radius: 10px; padding: 1.1rem 1.3rem 1.0rem; background: rgba(128,128,128,0.06); margin: 0.6rem 0 1rem; }
.card.real { border-left-color: #1f9d6b; }
.card.unc { border-left-color: #d9962b; }
.card.fake { border-left-color: #d64545; }
.card-label { font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase; opacity: 0.6; }
.card-title { font-size: 1.55rem; font-weight: 700; margin: 0.15rem 0 0.1rem; }
.card-sub { opacity: 0.8; margin-bottom: 1rem; }
.gauge { position: relative; display: flex; height: 10px; border-radius: 6px; margin-top: 0.4rem; }
.zone { height: 100%; }
.z-real { width: 30%; background: rgba(31,157,107,0.75); border-radius: 6px 0 0 6px; }
.z-unc { width: 40%; background: rgba(217,150,43,0.75); }
.z-fake { width: 30%; background: rgba(214,69,69,0.75); border-radius: 0 6px 6px 0; }
.marker { position: absolute; top: -5px; width: 4px; height: 20px; border-radius: 2px; background: currentColor; transform: translateX(-50%); box-shadow: 0 0 0 2px rgba(128,128,128,0.35); }
.gauge-labels { display: flex; font-size: 0.75rem; opacity: 0.6; margin-top: 0.4rem; }
.gauge-labels span { text-align: center; }
.gauge-labels span:nth-child(1) { flex: 3; }
.gauge-labels span:nth-child(2) { flex: 4; }
.gauge-labels span:nth-child(3) { flex: 3; }
.note { border: 1px solid rgba(128,128,128,0.28); border-radius: 8px; padding: 0.7rem 0.95rem; font-size: 0.92rem; background: rgba(217,150,43,0.08); margin-bottom: 1rem; }
.section-title { font-size: 1.05rem; font-weight: 600; margin: 1rem 0 0.3rem; }
.disclaimer { font-size: 0.82rem; opacity: 0.6; margin-top: 2rem; border-top: 1px solid rgba(128,128,128,0.25); padding-top: 0.8rem; }
[data-testid="stMetric"] { border: 1px solid rgba(128,128,128,0.25); border-radius: 10px; padding: 0.7rem 0.9rem; background: rgba(128,128,128,0.05); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------ models
@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(MODEL)
    model = AutoModelForImageClassification.from_pretrained(MODEL).to(device).eval()
    fake_idx = [i for i, l in model.config.id2label.items() if "fake" in l.lower()][0]
    return processor, model, int(fake_idx), device


@st.cache_resource
def load_detector():
    """MediaPipe face detector if available, otherwise OpenCV's Haar cascade."""
    try:
        import mediapipe as mp
        if os.path.exists("blaze_face_short_range.tflite"):
            opts = mp.tasks.vision.FaceDetectorOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path="blaze_face_short_range.tflite"),
                min_detection_confidence=0.5)
            return "mp", mp.tasks.vision.FaceDetector.create_from_options(opts), mp
    except Exception:
        pass
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return "haar", cascade, None


processor, model, FAKE_IDX, DEVICE = load_model()
DETECTOR = load_detector()


# ------------------------------------------------------------ pipeline
def detect_box(rgb):
    """Largest face as (x, y, w, h), or None."""
    kind, det, mp = DETECTOR
    if kind == "mp":
        img = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=np.ascontiguousarray(rgb))
        found = det.detect(img).detections
        if not found:
            return None
        b = max(found, key=lambda d: d.bounding_box.width
                * d.bounding_box.height).bounding_box
        return b.origin_x, b.origin_y, b.width, b.height
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = det.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, bw, bh = max(faces, key=lambda f: f[2] * f[3])
    return int(x), int(y), int(bw), int(bh)


def crop_face(rgb, framing, margin, fallback=True):
    """Returns (region, status). With fallback=False, region is None if no face."""
    if framing == "No crop":
        return rgb, "Whole image (no cropping)"
    box = detect_box(rgb)
    if box is None:
        if fallback:
            return rgb, "No face detected, whole image used"
        return None, "No face detected"
    h, w, _ = rgb.shape
    x, y, bw, bh = box
    if framing == "Manual margin":
        mx, my = int(bw * margin), int(bh * margin)
        x1, y1 = max(x - mx, 0), max(y - my, 0)
        x2, y2 = min(x + bw + mx, w), min(y + bh + my, h)
        return rgb[y1:y2, x1:x2], f"Manual margin {margin:.1f} around the face"
    if bw / w >= ALREADY_FRAMED:
        return rgb, "Face already fills the frame, image used as-is"
    side = int(min(bw / TARGET_RATIO, h, w))
    cx, cy = x + bw / 2, y + bh / 2
    x1 = int(min(max(cx - side / 2, 0), w - side))
    y1 = int(min(max(cy - side / 2, 0), h - side))
    return rgb[y1:y1 + side, x1:x1 + side], "Cropped around the face (Auto)"


def predict(images):
    """Fake probability (0 to 1) for each PIL image."""
    out = []
    for i in range(0, len(images), 16):
        inputs = processor(images=images[i:i + 16], return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1)[:, FAKE_IDX]
        out += probs.cpu().tolist()
    return out


def zone(p):
    return "Fake" if p >= FAKE_T else "Real" if p <= REAL_T else "Uncertain"


# ------------------------------------------------------------ UI helpers
def show_image(img, caption=None):
    try:
        st.image(img, caption=caption, width="stretch")
    except Exception:
        st.image(img, caption=caption, use_container_width=True)


def show_chart(chart):
    try:
        st.altair_chart(chart, width="stretch")
    except Exception:
        st.altair_chart(chart, use_container_width=True)


def verdict_card(p, subject):
    if p >= FAKE_T:
        cls, title = "fake", "Likely AI-manipulated"
        sub = f"The model rates this {subject} as likely fake."
    elif p <= REAL_T:
        cls, title = "real", "Likely real"
        sub = f"The model rates this {subject} as likely real."
    else:
        cls, title = "unc", "Uncertain"
        sub = f"The model cannot tell for this {subject}. Treat the result with caution."
    pct = min(max(p, 0.0), 1.0) * 100
    html = (
        f'<div class="card {cls}">'
        '<div class="card-label">Verdict</div>'
        f'<div class="card-title">{title}</div>'
        f'<div class="card-sub">{sub} Fake probability: <b>{pct:.0f}%</b></div>'
        '<div class="gauge">'
        '<div class="zone z-real"></div><div class="zone z-unc"></div>'
        '<div class="zone z-fake"></div>'
        f'<div class="marker" style="left:{pct:.1f}%"></div></div>'
        '<div class="gauge-labels"><span>Real</span><span>Uncertain</span>'
        '<span>Fake</span></div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def analyze_video(vid, framing, margin, n_frames):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(vid.getvalue())
        path = tmp.name
    cap = None
    try:
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_v = cap.get(cv2.CAP_PROP_FPS) or 0
        if total <= 0:
            return {"name": vid.name, "error": "This file could not be read as a video."}
        if fps_v and total / fps_v > MAX_VIDEO_SECONDS:
            return {"name": vid.name,
                    "error": f"Videos are limited to {MAX_VIDEO_SECONDS} seconds."}
        crops, ids = [], []
        bar = st.progress(0.0, text="Extracting faces")
        for k in range(n_frames):
            idx = int(k * total / n_frames)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok:
                region, _ = crop_face(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                      framing, margin, fallback=False)
                if region is not None:
                    crops.append(region)
                    ids.append(idx)
            bar.progress((k + 1) / n_frames, text="Extracting faces")
        bar.empty()
        if not crops:
            return {"name": vid.name, "error": "No faces were found in the sampled frames."}
        with st.spinner("Classifying faces"):
            probs = predict([Image.fromarray(c) for c in crops])
        return {"name": vid.name, "ids": ids, "probs": probs,
                "crops": crops, "sampled": n_frames}
    finally:
        if cap is not None:
            cap.release()
        os.remove(path)


# ------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### Settings")
    framing = st.radio(
        "Face framing", ["Auto", "Manual margin", "No crop"],
        help="Auto keeps already-framed faces as they are and crops a square "
             "window around small faces in wide shots.")
    margin = 0.6
    if framing == "Manual margin":
        margin = st.slider("Crop margin", 0.0, 1.0, 0.6, 0.1)
        st.caption("Margins below about 0.3 cut off part of the face and can "
                   "make any video look fake.")
    n_frames = st.slider("Video: frames to sample", 5, 30, 12)

    st.markdown("### About")
    st.markdown(f"**Model**  \n`{MODEL}`")
    st.markdown(f"**Running on**  \n{DEVICE.upper()}")
    st.markdown("**Face detector**  \n"
                + ("MediaPipe" if DETECTOR[0] == "mp" else "OpenCV Haar cascade"))
    st.markdown(f"**Verdict zones**  \nReal up to {REAL_T:.0%}, uncertain up to "
                f"{FAKE_T:.0%}, fake above.")
    st.caption("Privacy: uploads are processed in memory and not kept. Only "
               "upload faces you have permission to analyse.")


# ------------------------------------------------------------ main page
st.markdown(
    '<div class="app-title">Deepfake Detector</div>'
    '<div class="app-sub">Upload a face image or a short video. The app locates '
    'the face, classifies it, and reports a confidence score.</div>',
    unsafe_allow_html=True)

with st.expander("How it works"):
    st.markdown(
        "1. **Face detection:** the largest face is located in the image or in each sampled video frame.\n"
        "2. **Framing:** the face is cropped so that it is framed like the training data.\n"
        "3. **Classification:** a Vision Transformer outputs the probability that the face is AI-manipulated.\n"
        "4. **Verdict:** scores in the middle zone are reported as Uncertain instead of forcing an answer. "
        "For video, the probabilities from all sampled frames are averaged.")

tab_img, tab_vid = st.tabs(["Image analysis", "Video analysis"])

# ---- image tab
with tab_img:
    up = st.file_uploader("Upload a face image (JPG or PNG)",
                          type=["jpg", "jpeg", "png"], key="img")
    rgb = None
    if up is not None:
        try:
            rgb = np.array(Image.open(up).convert("RGB"))
        except Exception:
            st.error("This file could not be read as an image.")
    if rgb is not None:
        region, status = crop_face(rgb, framing, margin)
        p = predict([Image.fromarray(region)])[0]
        c1, c2 = st.columns(2)
        with c1:
            show_image(rgb, "Uploaded image")
        with c2:
            show_image(region, "Region analysed")
        verdict_card(p, "image")
        with st.expander("Details"):
            details = pd.DataFrame({
                "Measure": ["Fake probability", "Real probability",
                            "Framing decision", "Analysed region (pixels)"],
                "Value": [f"{p * 100:.1f}%", f"{(1 - p) * 100:.1f}%", status,
                          f"{region.shape[1]} x {region.shape[0]}"],
            }).set_index("Measure")
            st.table(details)

# ---- video tab
with tab_vid:
    st.markdown(
        '<div class="note"><b>Note:</b> video results are less reliable than image '
        'results. In testing, the verdict on video depended on how tightly the face '
        'was cropped, and a confidently wrong answer is possible. Use Auto framing.</div>',
        unsafe_allow_html=True)
    vid = st.file_uploader("Upload a short video (MP4, MOV or AVI, up to 60 seconds)",
                           type=["mp4", "mov", "avi"], key="vid")
    run = st.button("Analyze video", type="primary", disabled=vid is None)
    if vid is not None and run:
        st.session_state["vres"] = analyze_video(vid, framing, margin, n_frames)

    res = st.session_state.get("vres")
    if vid is not None and res is not None and res.get("name") == vid.name:
        if "error" in res:
            st.error(res["error"])
        else:
            probs, ids = res["probs"], res["ids"]
            mean_p = float(np.mean(probs))
            flagged = sum(p >= FAKE_T for p in probs)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Frames analysed", f"{len(probs)} of {res['sampled']}")
            m2.metric("Average fake probability", f"{mean_p * 100:.0f}%")
            m3.metric("Frames flagged fake", f"{flagged} of {len(probs)}")
            m4.metric("Peak fake probability", f"{max(probs) * 100:.0f}%")

            verdict_card(mean_p, "video")

            st.markdown('<div class="section-title">Fake probability across the video</div>',
                        unsafe_allow_html=True)
            df = pd.DataFrame({"Frame": ids, "Fake probability": probs})
            line = alt.Chart(df).mark_line(point=True).encode(
                x=alt.X("Frame:Q", title="Frame number"),
                y=alt.Y("Fake probability:Q", title="Fake probability",
                        scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                tooltip=["Frame", alt.Tooltip("Fake probability:Q", format=".1%")])
            rules = alt.Chart(pd.DataFrame({"y": [REAL_T, FAKE_T]})).mark_rule(
                strokeDash=[5, 5], opacity=0.6).encode(y="y:Q")
            show_chart((line + rules).properties(height=280))
            st.caption("Dashed lines mark the 30% and 70% verdict thresholds.")

            table = pd.DataFrame({
                "Frame number": ids,
                "Fake probability (%)": [round(p * 100, 1) for p in probs],
                "Verdict": [zone(p) for p in probs],
            })
            with st.expander("Per-frame scores"):
                st.dataframe(table, hide_index=True)
                st.download_button("Download scores (CSV)",
                                   table.to_csv(index=False).encode("utf-8"),
                                   file_name="deepfake_scores.csv", mime="text/csv")
            with st.expander("Analysed faces"):
                st.image(res["crops"],
                         caption=[f"Frame {i}: {p * 100:.0f}%" for i, p in zip(ids, probs)],
                         width=110)

st.markdown(
    '<div class="disclaimer">Results are probabilistic estimates from a pre-trained '
    'model. Detectors can fail on new sources, compression and newer generators, and '
    'can miss fakes with high confidence. The output is evidence, not proof, and '
    'should never be the sole basis for accusing anyone.</div>',
    unsafe_allow_html=True)
