import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL = "dima806/deepfake_vs_real_image_detection"
REAL_T, FAKE_T = 0.30, 0.70      # between these = "Uncertain"
MARGIN = 0.6
TARGET_RATIO = 0.42   # median face width / image width in the benchmark

st.set_page_config(page_title="Deepfake Detector", page_icon="🕵️", layout="wide")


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


def crop_face(rgb):
    """Returns the largest face (with margin) as an RGB array, or None."""
    if st.session_state.get("framing", "Auto") == "No crop":
        return rgb
    kind, det, mp = DETECTOR
    h, w, _ = rgb.shape
    if kind == "mp":
        img = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=np.ascontiguousarray(rgb))
        found = det.detect(img).detections
        if not found:
            return None
        b = max(found, key=lambda d: d.bounding_box.width * d.bounding_box.height).bounding_box
        x, y, bw, bh = b.origin_x, b.origin_y, b.width, b.height
    else:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        faces = det.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(faces) == 0:
            return None
        x, y, bw, bh = [int(v) for v in max(faces, key=lambda f: f[2] * f[3])]
    if st.session_state.get("framing", "Auto") == "Manual margin":
        margin = st.session_state.get("margin", MARGIN)
        mx, my = int(bw * margin), int(bh * margin)
        x1, y1 = max(x - mx, 0), max(y - my, 0)
        x2, y2 = min(x + bw + mx, w), min(y + bh + my, h)
        return rgb[y1:y2, x1:x2]
    # Auto: if the face already fills the frame, keep the image as-is
    if bw / w >= 0.35:
        return rgb
    # Auto: square window sized so the face width is TARGET_RATIO of the crop
    side = int(min(bw / TARGET_RATIO, h, w))
    cx, cy = x + bw / 2, y + bh / 2
    x1 = int(min(max(cx - side / 2, 0), w - side))
    y1 = int(min(max(cy - side / 2, 0), h - side))
    return rgb[y1:y1 + side, x1:x1 + side]


def predict(images):
    """Fake probability (0-1) for each PIL image."""
    out = []
    for i in range(0, len(images), 16):
        inputs = processor(images=images[i:i + 16], return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1)[:, FAKE_IDX]
        out += probs.cpu().tolist()
    return out


def show_verdict(p, what="image"):
    if p >= FAKE_T:
        st.error(f"Likely AI-manipulated: {p * 100:.0f}% fake probability")
    elif p <= REAL_T:
        st.success(f"Likely real: {p * 100:.0f}% fake probability")
    else:
        st.warning(f"Uncertain: {p * 100:.0f}% fake probability. "
                   f"The model cannot tell for this {what}.")
    st.progress(min(max(p, 0.0), 1.0))


# ---------------------------------------------------------------- UI
st.title("🕵️ Deepfake Detector")
st.caption("Upload a face image or a short video. The app finds the face, "
           "classifies it, and reports a confidence score.")

with st.sidebar:
    st.header("Preprocessing")
    st.radio("Framing", ["Auto", "Manual margin", "No crop"], key="framing")
    st.slider("Manual margin", 0.0, 1.0, 0.6, 0.1, key="margin")
    st.caption("Margins below about 0.3 cut off part of the face and can make any video look fake.")
    st.header("About")
    st.write(f"Model: `{MODEL}`")
    st.write(f"Running on: **{DEVICE.upper()}**")
    st.write(f"Face detector: **{'MediaPipe' if DETECTOR[0] == 'mp' else 'OpenCV Haar'}**")
    st.write(f"Verdict zones: real below {REAL_T:.0%}, uncertain in between, "
             f"fake above {FAKE_T:.0%}.")
    st.warning("Detectors work well on data like their training set and can fail "
               "on new sources, compression or newer generators, and it can "
               "miss fakes with high confidence. Treat the result as "
               "evidence, not proof.")

tab_img, tab_vid = st.tabs(["🖼️ Image", "🎬 Video"])

with tab_img:
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="img")
    if up:
        rgb = np.array(Image.open(up).convert("RGB"))
        face = crop_face(rgb)
        if face is None:
            st.info("No face detected, so the whole image is analysed instead.")
            face = rgb
        c1, c2 = st.columns(2)
        c1.image(rgb, caption="Uploaded image", use_container_width=True)
        c2.image(face, caption="Analysed region", use_container_width=True)
        show_verdict(predict([Image.fromarray(face)])[0])

with tab_vid:
    vid = st.file_uploader("Upload a short video", type=["mp4", "mov", "avi"], key="vid")
    n_frames = st.slider("Frames to sample", 5, 30, 12)
    st.warning("Video results are less reliable than image results. In my tests, the verdict on video depended on how tightly the face was cropped, and a confidently wrong answer is possible. Use Auto framing.")
    if vid and st.button("Analyze video"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(vid.read())
            path = tmp.name

        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        crops, ids = [], []
        bar = st.progress(0.0, text="Extracting faces...")
        for k in range(n_frames):
            idx = int(k * total / n_frames)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok:
                face = crop_face(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if face is not None:
                    crops.append(Image.fromarray(face))
                    ids.append(idx)
            bar.progress((k + 1) / n_frames, text="Extracting faces...")
        cap.release()
        os.remove(path)
        bar.empty()

        if not crops:
            st.error("No faces were found in the sampled frames.")
        else:
            probs = predict(crops)
            mean_p = float(np.mean(probs))
            flagged = sum(p >= FAKE_T for p in probs)

            m1, m2, m3 = st.columns(3)
            m1.metric("Frames with a face", f"{len(crops)} / {n_frames}")
            m2.metric("Average fake probability", f"{mean_p * 100:.0f}%")
            m3.metric("Frames flagged fake", f"{flagged} / {len(crops)}")

            show_verdict(mean_p, "video")
            st.subheader("Fake probability across the video")
            st.line_chart(pd.DataFrame({"fake probability": probs}, index=ids))
            with st.expander("Analysed faces"):
                st.image([np.array(c) for c in crops],
                         caption=[f"frame {i}: {p * 100:.0f}%" for i, p in zip(ids, probs)],
                         width=110)
