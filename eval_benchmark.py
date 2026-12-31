import csv
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL = sys.argv[3] if len(sys.argv) > 3 else "prithivMLmods/Deep-Fake-Detector-v2-Model"
root = Path(sys.argv[1])                       # e.g. benchmark
N = int(sys.argv[2]) if len(sys.argv) > 2 else 150   # images per class
BATCH = 32

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoImageProcessor.from_pretrained(MODEL)
model = AutoModelForImageClassification.from_pretrained(MODEL).to(device).eval()

labels = model.config.id2label
fake_idx = [i for i, l in labels.items() if "fake" in l.lower()][0]
print("Classes:", labels, "| fake class index:", fake_idx)


def find_dir(name):
    return next(d for d in root.rglob("*") if d.is_dir() and d.name.lower() == name)


random.seed(0)
samples = []   # (path, true_label) with 1 = fake, 0 = real
for name, true in (("real", 0), ("fake", 1)):
    files = [p for p in find_dir(name).rglob("*")
             if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    for p in random.sample(files, min(N, len(files))):
        samples.append((p, true))
print("Images:", len(samples))

y_true, y_pred, fake_probs = [], [], []
for i in range(0, len(samples), BATCH):
    chunk = samples[i:i + BATCH]
    imgs = [Image.open(p).convert("RGB") for p, _ in chunk]
    inputs = processor(images=imgs, return_tensors="pt").to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1).cpu()
    for (p, true), pr in zip(chunk, probs):
        fp = pr[fake_idx].item()
        y_true.append(true)
        fake_probs.append(fp)
        y_pred.append(1 if fp > 0.5 else 0)

print("\n", classification_report(y_true, y_pred, target_names=["Real", "Fake"], digits=3))

cm = confusion_matrix(y_true, y_pred)
print("Confusion matrix [[TN FP] [FN TP]]:\n", cm)
ConfusionMatrixDisplay(cm, display_labels=["Real", "Fake"]).plot(cmap="Blues")
plt.title(f"{MODEL.split('/')[-1]} (n={len(samples)})")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")

with open("results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["path", "true", "fake_prob"])
    for (p, t), fp in zip(samples, fake_probs):
        w.writerow([p, t, f"{fp:.4f}"])
print("\nSaved confusion_matrix.png and results.csv")
