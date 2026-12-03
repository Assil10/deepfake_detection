from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import timm
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.requests import Request
from torchvision import transforms as T

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
MODELS_DIR = ROOT_DIR / "models"

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
THRESHOLD = 0.5
UNCERTAIN_LOW = 0.35
UNCERTAIN_HIGH = 0.65
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

Image.MAX_IMAGE_PIXELS = 50_000_000

MODEL_CATALOG: list[dict[str, Any]] = [
    {
        "id": "efficientformer_l1_v1",
        "name": "EfficientFormer-L1 Combined v1",
        "file": "model_combined_efficientformer_l1.pth",
        "arch": "efficientformer_l1",
        "version": "v1",
        "recommended": True,
        "scope": "Trained on CIFAKE + real/fake faces. Balanced baseline in this repo; performance can drop on unseen domains.",
    },
    {
        "id": "efficientformer_l1_v2",
        "name": "EfficientFormer-L1 Combined v2",
        "file": "model_combined_efficientformer_l1_v2.pth",
        "arch": "efficientformer_l1",
        "version": "v2",
        "recommended": False,
        "scope": "Robust-training variant. Better on some external sets, weaker on unseen fake faces in project evals.",
    },
    {
        "id": "efficientformer_l1_v3",
        "name": "EfficientFormer-L1 Combined v3",
        "file": "model_combined_efficientformer_l1_v3.pth",
        "arch": "efficientformer_l1",
        "version": "v3",
        "recommended": False,
        "scope": "Robust-training variant. Improved some external metrics, but failed on unseen fake faces in project evals.",
    },
]

transform = T.Compose(
    [
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)

app = FastAPI(title="Authenticity Desk", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

_model_cache: dict[str, torch.nn.Module] = {}


def available_models() -> list[dict[str, Any]]:
    models = []
    for item in MODEL_CATALOG:
        path = MODELS_DIR / item["file"]
        if path.exists():
            models.append({**item, "path": str(path), "available": True})
    return models


def get_model_entry(model_id: str | None) -> dict[str, Any]:
    models = available_models()
    if not models:
        raise RuntimeError(
            "No supported model checkpoints were found in models/. "
            "Expected model_combined_efficientformer_l1*.pth."
        )
    if not model_id:
        for model in models:
            if model.get("recommended"):
                return model
        return models[0]
    for model in models:
        if model["id"] == model_id:
            return model
    raise HTTPException(400, f"Unknown model '{model_id}'.")


def load_model(model_id: str | None) -> dict[str, Any]:
    entry = get_model_entry(model_id)
    key = entry["id"]
    if key not in _model_cache:
        path = Path(entry["path"])
        model = timm.create_model(entry["arch"], pretrained=False, num_classes=2)
        try:
            state = torch.load(path, map_location=DEVICE, weights_only=True)
        except TypeError:
            state = torch.load(path, map_location=DEVICE)
        model.load_state_dict(state)
        model.to(DEVICE).eval()
        _model_cache[key] = model
    out = dict(entry)
    out["model"] = _model_cache[key]
    return out


@app.get("/")
def index(request: Request):
    models = available_models()
    default_model = get_model_entry(None)
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "models": models,
            "default_model": default_model,
            "threshold": THRESHOLD,
            "uncertain_low": UNCERTAIN_LOW,
            "uncertain_high": UNCERTAIN_HIGH,
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
            "allowed_formats": "JPG, PNG, WEBP, BMP",
            "device": DEVICE,
        },
    )


@app.get("/api/models")
def models():
    return {
        "models": [
            {
                "id": m["id"],
                "name": m["name"],
                "version": m["version"],
                "recommended": m["recommended"],
                "scope": m["scope"],
                "file": m["file"],
            }
            for m in available_models()
        ],
        "default_model_id": get_model_entry(None)["id"],
    }


@app.get("/health", include_in_schema=False)
@app.get("/api/health")
def health():
    default_model = get_model_entry(None)
    return {
        "status": "ok",
        "device": DEVICE,
        "default_model_id": default_model["id"],
        "default_model": default_model["name"],
        "input_size": IMG_SIZE,
        "threshold": THRESHOLD,
        "uncertain_band": [UNCERTAIN_LOW, UNCERTAIN_HIGH],
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "allowed_formats": sorted(ALLOWED_SUFFIXES),
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), model_id: str | None = Form(None)):
    suffix = Path(file.filename or "").suffix.lower()
    if file.content_type and file.content_type not in ALLOWED_TYPES and suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(400, "Upload a JPG, PNG, WEBP, or BMP image.")

    contents = await file.read()
    if not contents:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is too large. Maximum size is 25 MB.")

    try:
        with Image.open(io.BytesIO(contents)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.load()
            width, height = image.size
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "That file is not a readable image.")

    entry = load_model(model_id)
    model = entry["model"]

    x = transform(image).unsqueeze(0).to(DEVICE)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0]
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - started) * 1000

    p_fake = float(probs[0].item())
    p_real = float(probs[1].item())
    is_fake = p_fake >= THRESHOLD
    uncertain = UNCERTAIN_LOW <= p_fake <= UNCERTAIN_HIGH
    confidence = max(p_fake, p_real)

    if uncertain:
        band = "uncertain"
    elif confidence >= 0.8:
        band = "confident"
    else:
        band = "leaning"

    return {
        "label": "AI-generated" if is_fake else "Real",
        "decision": "fake" if is_fake else "real",
        "confidence": confidence,
        "confidence_band": band,
        "uncertain": uncertain,
        "uncertain_band": [UNCERTAIN_LOW, UNCERTAIN_HIGH],
        "threshold": THRESHOLD,
        "fake_probability": p_fake,
        "real_probability": p_real,
        "filename": file.filename or "uploaded-image",
        "content_type": file.content_type or "",
        "file_size_bytes": len(contents),
        "width": width,
        "height": height,
        "model": {
            "id": entry["id"],
            "name": entry["name"],
            "version": entry["version"],
            "file": entry["file"],
            "arch": entry["arch"],
            "recommended": entry["recommended"],
            "scope": entry["scope"],
        },
        "device": DEVICE,
        "input_size": IMG_SIZE,
        "latency_ms": round(latency_ms, 1),
        "limits": {
            "max_upload_bytes": MAX_UPLOAD_BYTES,
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
            "allowed_formats": sorted(ALLOWED_SUFFIXES),
        },
        "disclaimer": (
            "Model estimate for research/demo use. Performance can drop on out-of-domain "
            "images, unseen generators, heavy edits, or screenshots. Do not treat as forensic proof."
        ),
    }


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(413)
async def too_large(_: Request, exc):
    return JSONResponse(status_code=413, content={"detail": str(exc)})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
