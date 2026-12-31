import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL = "dima806/deepfake_vs_real_image_detection"
VIDEO = sys.argv[1] if len(sys.argv) > 1 else "video.mp4"
N_BENCH, N_FRAMES = 100, 12

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoImageProcessor.from_pretrained(MODEL)
model = AutoModelForImageClassification.from_pretrained(MODEL).to(device).eval()
fake_idx = [i for i, l in model.config.id2label.items() if "fake" in l.lower()][0]

use_mp = os.path.exists("blaze_face_short_range.tflite")
if use_mp:
    import mediapipe as mp
    det = mp.tasks.vision.FaceDetector.create_from_options(
        mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path="blaze_face_short_range.tflite"),
            min_detection_confidence=0.5))
else:
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
print("Face detector:", "MediaPipe" if use_mp else "Haar")


def get_box(rgb):
    if use_mp:
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        found = det.detect(img).detections
        if not found:
            return None
        b = max(found, key=lambda d: d.bounding_box.width * d.bounding_box.height).bounding_box
        return b.origin_x, b.origin_y, b.width, b.height
    faces = det.detectMultiScale(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 1.1, 5, minSize=(60, 60))
    return None if len(faces) == 0 else tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))


def margin_crop(rgb, box, m):
    h, w, _ = rgb.shape
    x, y, bw, bh = box
    mx, my = int(bw * m), int(bh * m)
    return rgb[max(y - my, 0):min(y + bh + my, h), max(x - mx, 0):min(x + bw + mx, w)]


def norm_crop(rgb, box, ratio):
    """Square window around the face so the face width = ratio * window width."""
    h, w, _ = rgb.shape
    x, y, bw, bh = box
    side = int(min(bw / ratio, h, w))
    cx, cy = x + bw / 2, y + bh / 2
    x1 = int(min(max(cx - side / 2, 0), w - side))
    y1 = int(min(max(cy - side / 2, 0), h - side))
    return rgb[y1:y1 + side, x1:x1 + side]


def fake_probs(images):
    out = []
    for i in range(0, len(images), 32):
        inputs = processor(images=images[i:i + 32], return_tensors="pt").to(device)
        with torch.no_grad():
            out += torch.softmax(model(**inputs).logits, dim=-1)[:, fake_idx].cpu().tolist()
    return np.array(out)


# ---------- 1. Benchmark: measure how big the face is in the training-style images
random.seed(0)
root = Path("benchmark")
data = []
for name, true in (("real", 0), ("fake", 1)):
    d = next(p for p in root.rglob("*") if p.is_dir() and p.name.lower() == name)
    files = [p for p in d.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    for p in random.sample(files, N_BENCH):
        data.append((np.array(Image.open(p).convert("RGB")), true))
boxes = [get_box(rgb) for rgb, _ in data]
ratios = [b[2] / rgb.shape[1] for (rgb, _), b in zip(data, boxes) if b is not None]
RATIO = float(np.median(ratios))
print(f"\nFace found in {len(ratios)}/{len(data)} benchmark images")
print(f"Median face width / image width = {RATIO:.2f}  (this is the target framing)\n")

true = np.array([t for _, t in data]).astype(bool)
print("Benchmark accuracy (200 images):")
for label, fn in (("whole image", lambda r, b: r),
                  ("normalized crop", lambda r, b: r if b is None else norm_crop(r, b, RATIO))):
    imgs = [Image.fromarray(fn(rgb, b)) for (rgb, _), b in zip(data, boxes)]
    pred = fake_probs(imgs) > 0.5
    print(f"  {label:16s} acc {(pred == true).mean() * 100:5.1f}% | "
          f"real {(~pred[~true]).mean() * 100:5.1f}% | fake {pred[true].mean() * 100:5.1f}%")

# ---------- 2. Your video
cap = cv2.VideoCapture(VIDEO)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frames = []
for k in range(N_FRAMES):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(k * total / N_FRAMES))
    ok, f = cap.read()
    if ok:
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        b = get_box(rgb)
        if b is not None:
            frames.append((rgb, b))
print(f"\nVideo: {VIDEO} | frames with a face: {len(frames)}/{N_FRAMES}")
print("Face width / frame width in the video:",
      f"{np.median([b[2] / rgb.shape[1] for rgb, b in frames]):.2f}")
print(f"{'setting':>16} | {'avg fake':>8} | flagged fake")
for label, fn in (("whole frame", lambda r, b: r),
                  ("margin 0.2", lambda r, b: margin_crop(r, b, 0.2)),
                  ("margin 1.0", lambda r, b: margin_crop(r, b, 1.0)),
                  ("normalized", lambda r, b: norm_crop(r, b, RATIO))):
    p = fake_probs([Image.fromarray(fn(rgb, b)) for rgb, b in frames])
    print(f"{label:>16} | {p.mean() * 100:7.1f}% | {int((p > 0.5).sum())}/{len(p)}")
