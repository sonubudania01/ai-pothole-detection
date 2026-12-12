
"""Memory-optimized Flask application for YOLOv8 pothole detection."""

import base64
import gc
import io
import os
import tempfile
import time
import logging
from pathlib import Path
from threading import Lock

BASE_DIR = Path(__file__).resolve().parent

# Configure cache directories
def _resolve_cache_dir():
    custom = os.environ.get("APP_CACHE_DIR")
    candidates = (
        [Path(custom)] if custom
        else [BASE_DIR / ".cache",
              Path(tempfile.gettempdir()) / "pothole_cache"]
    )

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

import torch
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model path
def _resolve_weights_path():
    env_path = os.environ.get("MODEL_PATH")

    candidates = (
        [Path(env_path)] if env_path else []
    ) + [
        BASE_DIR / "weights" / "best.pt",
        BASE_DIR / "runs" / "detect" / "pothole_yolov8n" / "weights" / "best.pt",
    ]

    for path in candidates:
        if path.is_file():
            return path

    raise FileNotFoundError(
        f"Trained weights not found. Checked: {candidates}"
    )


def _resolve_samples_dir():
    for candidate in (
        BASE_DIR / "static" / "samples",
        BASE_DIR / "archive (1)" / "valid" / "images"
    ):
        if candidate.is_dir():
            return candidate

    return BASE_DIR / "static" / "samples"


WEIGHTS_PATH = _resolve_weights_path()
VALID_IMAGES_DIR = _resolve_samples_dir()

ALLOWED_IMGSZ = {320, 416, 640}
MAX_IMAGE_SIDE = 1280
MAX_DETECTIONS = 30

SAMPLE_FILENAMES = [
    "55_jpg.rf.400e2e551363b197413591d43b898663.jpg",
    "13_jpg.rf.34885bb42e4ba1f9116aa9e124c95f82.jpg",
    "243_jpg.rf.fe58ca02b741c3fe23dc011b812d00a0.jpg",
    "596_jpg.rf.897113e5a3ee905d3afad5340386aa0b.jpg",
]

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

DEVICE = "0" if torch.cuda.is_available() else "cpu"

logger.info("Loading YOLO model from %s", WEIGHTS_PATH)
MODEL = YOLO(str(WEIGHTS_PATH))
logger.info("YOLO model loaded successfully. Device: %s", DEVICE)

# Prevent simultaneous predictions from increasing memory usage.
prediction_lock = Lock()


def _parse_conf(raw_conf):
    try:
        value = float(raw_conf) if raw_conf else 0.25
    except (ValueError, TypeError):
        value = 0.25

    return max(0.05, min(0.95, value))


def _parse_imgsz(raw_imgsz):
    try:
        value = int(raw_imgsz) if raw_imgsz else 320
    except (ValueError, TypeError):
        value = 320

    return value if value in ALLOWED_IMGSZ else 320


def _load_image_from_request():
    """Load and resize an uploaded or sample image."""

    if "image" in request.files and request.files["image"].filename:
        uploaded = request.files["image"]
        raw_bytes = uploaded.read()

        if not raw_bytes:
            raise ValueError("Uploaded image is empty.")

        try:
            img = Image.open(io.BytesIO(raw_bytes))
            img = ImageOps.exif_transpose(img).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("Invalid or corrupted image.") from exc

        source_name = uploaded.filename

    else:
        sample_name = request.form.get("sample", "").strip()

        if not sample_name:
            raise ValueError("Please upload an image or choose a sample.")

        if sample_name not in SAMPLE_FILENAMES:
            raise ValueError("Invalid sample image name.")

        sample_path = VALID_IMAGES_DIR / sample_name

        if not sample_path.is_file():
            raise ValueError("Sample image not found.")

        img = Image.open(sample_path)
        img = ImageOps.exif_transpose(img).convert("RGB")
        source_name = sample_name

    # Resize large images to reduce RAM usage.
    img.thumbnail(
        (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE),
        Image.Resampling.LANCZOS
    )

    return img, source_name


def _encode_jpeg_data_url(bgr_image):
    """Encode annotated image as compressed JPEG."""

    rgb_image = Image.fromarray(bgr_image[:, :, ::-1])

    buffer = io.BytesIO()
    rgb_image.save(
        buffer,
        format="JPEG",
        quality=80,
        optimize=True
    )

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    return f"data:image/jpeg;base64,{encoded}"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "device": DEVICE,
        "weights": str(WEIGHTS_PATH.relative_to(BASE_DIR)),
        "classes": MODEL.names
    })


@app.route("/api/samples")
def list_samples():
    available = [
        {"filename": name, "url": f"/api/samples/{name}"}
        for name in SAMPLE_FILENAMES
        if (VALID_IMAGES_DIR / name).is_file()
    ]

    return jsonify({"samples": available})


@app.route("/api/samples/<path:filename>")
def get_sample(filename):
    if filename not in SAMPLE_FILENAMES:
        return jsonify({"error": "Sample not found."}), 404

    return send_from_directory(VALID_IMAGES_DIR, filename)


@app.route("/api/predict", methods=["POST"])
def predict():

    pil_img = None
    results = None
    annotated_bgr = None

    try:
        pil_img, source_name = _load_image_from_request()

        conf = _parse_conf(request.form.get("conf"))
        imgsz = _parse_imgsz(request.form.get("imgsz"))

        width, height = pil_img.size
        img_area = max(1, width * height)

        logger.info(
            "Starting prediction: %s, size=%sx%s",
            source_name, width, height
        )

        start_time = time.perf_counter()

        with prediction_lock:
            with torch.inference_mode():
                results = MODEL.predict(
                    source=pil_img,
                    conf=conf,
                    imgsz=imgsz,
                    device=DEVICE,
                    max_det=MAX_DETECTIONS,
                    verbose=False,
                    stream=False
                )

            result = results[0]

            detections = []

            if result.boxes is not None and len(result.boxes) > 0:
                for idx, box in enumerate(result.boxes, start=1):
                    xyxy = [
                        round(float(v), 1)
                        for v in box.xyxy[0].tolist()
                    ]

                    box_area = max(
                        0.0,
                        (xyxy[2] - xyxy[0]) *
                        (xyxy[3] - xyxy[1])
                    )

                    cls_id = int(box.cls[0].item())

                    names = MODEL.names
                    label = (
                        names.get(cls_id, f"class_{cls_id}")
                        if isinstance(names, dict)
                        else names[cls_id]
                    )

                    detections.append({
                        "id": idx,
                        "label": str(label),
                        "confidence": round(
                            float(box.conf[0].item()), 4
                        ),
                        "bbox": xyxy,
                        "area_pct": round(
                            (box_area / img_area) * 100, 2
                        )
                    })

            # Create a compressed annotated image.
            annotated_bgr = result.plot(line_width=2)
            annotated_url = _encode_jpeg_data_url(annotated_bgr)

            elapsed_ms = round(
                (time.perf_counter() - start_time) * 1000, 1
            )

            response_data = {
                "filename": source_name,
                "width": width,
                "height": height,
                "conf": conf,
                "imgsz": imgsz,
                "inference_ms": elapsed_ms,
                "count": len(detections),
                "detections": detections,
                "annotated_image": annotated_url
            }

            logger.info(
                "Prediction complete: %s potholes, %.1f ms",
                len(detections), elapsed_ms
            )

        return jsonify(response_data)

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    except Exception:
        logger.exception("Prediction failed")
        return jsonify({
            "error": "Prediction failed. Check server logs for details."
        }), 500

    finally:
        pil_img = None
        results = None
        annotated_bgr = None
        gc.collect()


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({
        "error": "Image exceeds the 16 MB upload limit."
    }), 413


@app.errorhandler(500)
def internal_error(_error):
    logger.exception("Internal server error")
    return jsonify({"error": "Internal server error."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
