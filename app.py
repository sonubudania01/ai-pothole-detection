"""Flask web application for YOLOv8 pothole detection."""

import base64
import io
import os
import tempfile
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _resolve_cache_dir() -> Path:
    custom = os.environ.get("APP_CACHE_DIR")
    candidates = [Path(custom)] if custom else [BASE_DIR / ".cache", Path(tempfile.gettempdir()) / "pothole_cache"]
    for candidate in candidates:
        try:
            (candidate / "ultralytics").mkdir(parents=True, exist_ok=True)
            (candidate / "matplotlib").mkdir(parents=True, exist_ok=True)
            return candidate
        except OSError:
            continue
    return Path(tempfile.gettempdir())


CACHE_DIR = _resolve_cache_dir()
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_DIR / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO


def _resolve_weights_path() -> Path:
    env_path = os.environ.get("MODEL_PATH")
    candidates = [
        *( [Path(env_path)] if env_path else [] ),
        BASE_DIR / "weights" / "best.pt",
        BASE_DIR / "runs" / "detect" / "pothole_yolov8n" / "weights" / "best.pt",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Trained weights not found. Checked: {[str(p) for p in candidates]}")


def _resolve_samples_dir() -> Path:
    for candidate in (BASE_DIR / "static" / "samples", BASE_DIR / "archive (1)" / "valid" / "images"):
        if candidate.is_dir():
            return candidate
    return BASE_DIR / "static" / "samples"


WEIGHTS_PATH = _resolve_weights_path()
VALID_IMAGES_DIR = _resolve_samples_dir()
ALLOWED_IMGSZ = {320, 416, 640}
SAMPLE_FILENAMES = [
    "55_jpg.rf.400e2e551363b197413591d43b898663.jpg",
    "13_jpg.rf.34885bb42e4ba1f9116aa9e124c95f82.jpg",
    "243_jpg.rf.fe58ca02b741c3fe23dc011b812d00a0.jpg",
    "596_jpg.rf.897113e5a3ee905d3afad5340386aa0b.jpg",
]

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

DEVICE = "0" if torch.cuda.is_available() else "cpu"
MODEL = YOLO(str(WEIGHTS_PATH))


def _encode_png_data_url(bgr_image: np.ndarray) -> str:
    """Encode an OpenCV BGR image as a base64 PNG data URL."""
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb_image).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _parse_conf(raw_conf: str | None) -> float:
    try:
        val = float(raw_conf) if raw_conf is not None else 0.25
    except ValueError:
        val = 0.25
    return max(0.05, min(0.95, val))


def _parse_imgsz(raw_imgsz: str | None) -> int:
    try:
        val = int(raw_imgsz) if raw_imgsz is not None else 320
    except ValueError:
        val = 320
    return val if val in ALLOWED_IMGSZ else 320


def _load_image_from_request() -> tuple[Image.Image, str]:
    """Load an RGB PIL image from either an uploaded file or a sample name."""
    if "image" in request.files and request.files["image"].filename:
        uploaded = request.files["image"]
        raw_bytes = uploaded.read()
        if not raw_bytes:
            raise ValueError("Uploaded file is empty.")
        try:
            img = Image.open(io.BytesIO(raw_bytes))
            img = ImageOps.exif_transpose(img).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("Unsupported or corrupted image file.") from exc
        return img, uploaded.filename

    sample_name = request.form.get("sample", "").strip()
    if sample_name:
        if sample_name not in SAMPLE_FILENAMES:
            raise ValueError("Invalid sample image name.")
        sample_path = VALID_IMAGES_DIR / sample_name
        if not sample_path.is_file():
            raise ValueError("Sample image not found on disk.")
        img = ImageOps.exif_transpose(Image.open(sample_path)).convert("RGB")
        return img, sample_name

    raise ValueError("Please upload an image or choose a sample image.")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "device": DEVICE,
            "weights": str(WEIGHTS_PATH.relative_to(BASE_DIR)),
            "classes": MODEL.names,
        }
    )


@app.route("/api/samples")
def list_samples():
    available = [
        {"filename": name, "url": f"/api/samples/{name}"}
        for name in SAMPLE_FILENAMES
        if (VALID_IMAGES_DIR / name).is_file()
    ]
    return jsonify({"samples": available})


@app.route("/api/samples/<path:filename>")
def get_sample(filename: str):
    if filename not in SAMPLE_FILENAMES:
        return jsonify({"error": "Sample not found."}), 404
    return send_from_directory(VALID_IMAGES_DIR, filename)


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        pil_img, source_name = _load_image_from_request()
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    conf = _parse_conf(request.form.get("conf"))
    imgsz = _parse_imgsz(request.form.get("imgsz"))
    width, height = pil_img.size
    img_area = max(1, width * height)

    t0 = time.perf_counter()
    results = MODEL.predict(
        source=pil_img,
        conf=conf,
        imgsz=imgsz,
        device=DEVICE,
        verbose=False,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    result = results[0]
    annotated_bgr = result.plot(line_width=max(2, round(max(width, height) / 300)))
    annotated_url = _encode_png_data_url(annotated_bgr)

    detections = []
    if result.boxes is not None and len(result.boxes) > 0:
        for idx, box in enumerate(result.boxes, start=1):
            xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
            box_area = max(0.0, (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]))
            cls_id = int(box.cls[0].item())
            label = str(MODEL.names.get(cls_id, f"class_{cls_id}"))
            detections.append(
                {
                    "id": idx,
                    "label": label,
                    "confidence": round(float(box.conf[0].item()), 4),
                    "bbox": xyxy,
                    "area_pct": round((box_area / img_area) * 100.0, 2),
                }
            )

    return jsonify(
        {
            "filename": source_name,
            "width": width,
            "height": height,
            "conf": conf,
            "imgsz": imgsz,
            "inference_ms": elapsed_ms,
            "count": len(detections),
            "detections": detections,
            "annotated_image": annotated_url,
        }
    )


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "Image file exceeds the 16 MB upload limit."}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    app.run(host=host, port=port, debug=False)
