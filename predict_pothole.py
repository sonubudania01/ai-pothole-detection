"""Run pothole detection inference with the trained YOLOv8 model."""

import argparse
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
(CACHE_DIR / "ultralytics").mkdir(parents=True, exist_ok=True)
(CACHE_DIR / "matplotlib").mkdir(parents=True, exist_ok=True)

os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_DIR / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pothole detection inference.")
    parser.add_argument(
        "--weights",
        type=str,
        default=str(BASE_DIR / "runs" / "detect" / "pothole_yolov8n" / "weights" / "best.pt"),
        help="Path to trained YOLO weights (.pt).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=str(BASE_DIR / "archive (1)" / "valid" / "images"),
        help="Image file, folder, video path, or webcam index.",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=320, help="Inference image size.")
    parser.add_argument(
        "--project",
        type=str,
        default=str(BASE_DIR / "runs" / "predict"),
        help="Output directory for annotated predictions.",
    )
    parser.add_argument("--name", type=str, default="pothole_preds", help="Prediction run name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )

    total_detections = 0
    for result in results:
        count = len(result.boxes) if result.boxes is not None else 0
        total_detections += count
        print(f"{Path(result.path).name}: {count} pothole(s)")

    out_dir = Path(args.project) / args.name
    print(f"Total detections: {total_detections} across {len(results)} item(s)")
    print(f"Annotated outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
