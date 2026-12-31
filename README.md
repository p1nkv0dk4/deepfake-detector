# Deepfake Detector (Image & Video)

A web app that predicts whether a face in an image or short video is **real or AI-manipulated**, with a confidence score.

**Live app:** https://deepfake-detector-67.streamlit.app/
**Demo video:** YOUR_VIDEO_LINK

## How it works

`image / sampled video frames -> face detection -> crop -> ViT classifier -> verdict`

- **Model:** `dima806/deepfake_vs_real_image_detection` (Vision Transformer)
- **Face detection:** MediaPipe, with OpenCV Haar cascade fallback
- **Framing (Auto):** uses the image as-is if the face fills at least 35% of its width, otherwise crops a square around the face
- **Video:** averages the fake probability across sampled frames
- **Verdict:** Real (below 30%), Uncertain (30–70%), Fake (above 70%)

## Results

On 300 test images (150 real, 150 fake) from the Kaggle [*Deepfake and Real Images*](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images) dataset:

| Model | Accuracy |
|---|---|
| dima806 (used in the app) | **98.7%** |
| prithivMLmods Deep-Fake-Detector-v2 | 14.7% (85.3% with labels flipped) |

## Limitations

- **Confident misses happen.** One AI-generated video scored below 1% fake at every sensible framing, possibly because it came from a newer generator (unverified).
- **Framing matters.** A tight crop (margin 0.2) flagged a real video as 99.7% fake. Video results are less reliable than image results.
- **Limited testing.** Benchmark images are tight face crops, possibly similar to the training data, and only a few videos were tested.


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
