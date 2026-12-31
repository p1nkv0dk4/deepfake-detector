import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL = "dima806/deepfake_vs_real_image_detection"
N = 100
MARGINS = [None, 0.0, 0.3, 0.6, 1.0]    # None = whole image, no cropping

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoImageProcessor.from_pretrained(MODEL)
model = AutoModelForImageClassification.from_pretrained(MODEL).to(device).eval()
fake_idx = [i for i, l in model.config.id2label.items() if "fake" in l.lower()][0]

# Face detector: MediaPipe if the model file exists, else OpenCV Haar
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
    if len(faces) == 0:
        return None
    return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))


def crop(rgb, box, margin):
    if margin is None or box is None:
        return rgb
    h, w, _ = rgb.shape
    x, y, bw, bh = box
    mx, my = int(bw * margin), int(bh * margin)
    return rgb[max(y - my, 0):min(y + bh + my, h), max(x - mx, 0):min(x + bw + mx, w)]


def fake_probs(images):
    out = []
    for i in range(0, len(images), 32):
        inputs = processor(images=images[i:i + 32], return_tensors="pt").to(device)
        with torch.no_grad():
            out += torch.softmax(model(**inputs).logits, dim=-1)[:, fake_idx].cpu().tolist()
    return out


random.seed(0)
root = Path("benchmark")
data = []   # (rgb array, true label)
for name, true in (("real", 0), ("fake", 1)):
    d = next(p for p in root.rglob("*") if p.is_dir() and p.name.lower() == name)
    files = [p for p in d.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    for p in random.sample(files, N):
        data.append((np.array(Image.open(p).convert("RGB")), true))

boxes = [get_box(rgb) for rgb, _ in data]
print(f"No face found in {sum(b is None for b in boxes)}/{len(boxes)} images (whole image used)\n")

print(f"{'margin':>8} | {'accuracy':>8} | {'real acc':>8} | {'fake acc':>8}")
for m in MARGINS:
    imgs = [Image.fromarray(crop(rgb, b, m)) for (rgb, _), b in zip(data, boxes)]
    pred = np.array([p > 0.5 for p in fake_probs(imgs)])
    true = np.array([t for _, t in data]).astype(bool)
    label = "whole" if m is None else f"{m:.1f}"
    print(f"{label:>8} | {(pred == true).mean() * 100:7.1f}% | "
          f"{(~pred[~true]).mean() * 100:7.1f}% | {pred[true].mean() * 100:7.1f}%")
