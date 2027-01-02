# Deepfake Detector (Image & Video)

A web app that predicts whether a face in an image or short video is **real or AI-manipulated**, with a confidence score.

**Live app:** https://deepfake-detector-67.streamlit.app/
**Demo video:** https://drive.google.com/file/d/1IrerEXUFQbUddhIPtRMbbMDQe2Q_I39L/view?usp=sharing

## How it works

`image / sampled video frames -> face detection -> crop -> ViT classifier -> verdict`

- **Model:** `dima806/deepfake_vs_real_image_detection` (Vision Transformer)
- **Face detection:** MediaPipe, with OpenCV Haar cascade fallback
- **Framing (Auto):** uses the image as-is if the face fills at least 35% of its width, otherwise crops a square around the face
- **Video:** averages the fake probability across sampled frames
- **Verdict:** Real (below 30%), Uncertain (30–70%), Fake (above 70%)

## Accuracy notes

On 300 test images (150 real, 150 fake) from the Kaggle [*Deepfake and Real Images*](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images) dataset:

| Model | Accuracy |
|---|---|
| dima806 (used in the app) | **98.7%** |
| prithivMLmods Deep-Fake-Detector-v2 | 14.7% (85.3% with labels flipped) |

Confusion matrices: `cm_dima806.png`, `cm_prithiv.png`. Per-image scores: `results_dima806.csv`, `results_prithiv.csv`.

**Errors (4 of 300):** two real faces flagged fake (`real_5085` 96%, `real_116` 80%) and two fakes missed (`fake_2411` 5.7%, `fake_186` 28% fake probability).

**Face framing** (100 real + 100 fake, `framing_test.py`):

| Preprocessing | Accuracy | Real | Fake |
|---|---|---|---|
| Whole image | 99.0% | 98% | 100% |
| Face-normalized crop | 95.5% | 91% | 100% |

**Video framing** (12 frames each, average fake probability):

| Video | Whole frame | Margin 0.2 | Margin 1.0 | Normalized |
|---|---|---|---|---|
| AI-generated #1 | 0.2% | 96.2% | 0.2% | 0.8% |
| Real selfie | 0.0% | **99.7%** | 0.1% | 0.3% |

| dima806 (used in the app) | prithivMLmods (inverted) |
|---|---|
| ![dima806](cm_dima806.png) | ![prithiv](cm_prithiv.png) |

## Limitations

- **Confident misses happen.** One AI-generated video scored below 1% fake at every sensible framing, possibly because it came from a newer generator (unverified).
- **Framing matters.** A tight crop (margin 0.2) flagged a real video as 99.7% fake. Video results are less reliable than image results.
- **Limited testing.** Benchmark images are tight face crops, possibly similar to the training data, and only a few videos were tested.

The output is evidence, not proof.

## Run locally

```bash
python3 -m venv df-env
source df-env/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

To reproduce the benchmark, extract the dataset's `Test` folder into `benchmark/` and run:

```bash
python eval_benchmark.py benchmark 150
```
