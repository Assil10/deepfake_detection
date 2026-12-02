# Authenticity Check (Web)

Local web front end for the deepfake detection project. Upload an image, pick a model checkpoint, and get a fake/real estimate with confidence, probability split, latency, and an uncertainty band.

![Analysis result](static/screenshots/ui-result.jpg)

## What it shows

- **Model/version selector** - defaults to `EfficientFormer-L1 Combined v1` (recommended). v2/v3 are exposed when their checkpoints exist in `models/`.
- **Served checkpoint details** - model name/version/file, device, 224×224 input, 50% fake threshold.
- **Upload limits** - JPG/PNG/WEBP/BMP, max 25 MB.
- **Confidence + uncertainty** - probabilities for AI-generated/Real, confidence badge, and an explicit uncertain band for fake probability between 35% and 65%.
- **Latency** - per-request inference time reported by the API/UI.
- **Disclaimer** - results are model estimates; performance can drop on out-of-domain images, unseen generators, heavy edits, or screenshots.

## Run

From the project root:

```bash
python web/app.py
```

Open http://127.0.0.1:8000

## API

- `GET /` - web UI
- `GET /api/health` - device/model/limits
- `GET /api/models` - available checkpoints
- `POST /api/predict` - multipart form: `file`, optional `model_id`

Example response fields:

```json
{
  "label": "Real",
  "decision": "real",
  "confidence": 0.818,
  "confidence_band": "confident",
  "uncertain": false,
  "uncertain_band": [0.35, 0.65],
  "threshold": 0.5,
  "fake_probability": 0.182,
  "real_probability": 0.818,
  "latency_ms": 1611.5,
  "model": { "id": "efficientformer_l1_v1", "version": "v1", "file": "model_combined_efficientformer_l1.pth" },
  "device": "cuda",
  "input_size": 224,
  "limits": { "max_upload_mb": 25, "allowed_formats": [".bmp", ".jpeg", ".jpg", ".png", ".webp"] },
  "disclaimer": "Model estimate for research/demo use..."
}
```

## Screenshots

| Empty state | Analysis result |
|---|---|
| ![Empty state](static/screenshots/ui-empty.jpg) | ![Result state](static/screenshots/ui-result.jpg) |

## Dependencies

```bash
pip install fastapi uvicorn python-multipart pillow torch torchvision timm jinja2
```
