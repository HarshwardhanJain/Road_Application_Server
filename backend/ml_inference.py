"""
ml_inference.py — YOLOv11x road damage detection inference module.

The model singleton is loaded once at server startup via load_model().
All inference runs through run_inference_on_image() which returns a
comprehensive result dict with every detection, the best detection,
the annotated image bytes, and timing info.
"""

import io
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).parent.parent / "detection_model.pt"
CONFIDENCE_THRESHOLD = 0.20
IOU_THRESHOLD        = 0.50  # NMS IoU threshold — boxes overlapping > 50% are suppressed

_model = None  # ultralytics YOLO singleton — set once at startup


def load_model() -> None:
    """Load YOLOv11x model into memory. Call once at server startup."""
    global _model
    if not MODEL_PATH.exists():
        logger.error("detection_model.pt not found at %s — inference disabled", MODEL_PATH)
        return
    try:
        from ultralytics import YOLO
        _model = YOLO(str(MODEL_PATH))
        logger.info("YOLOv11x model loaded successfully from %s", MODEL_PATH)
        logger.info("Model classes: %s", _model.names)
    except Exception:
        logger.exception("Failed to load YOLOv11x model — inference disabled")
        _model = None


def is_model_loaded() -> bool:
    return _model is not None


def run_inference_on_image(image_bytes: bytes) -> dict:
    """
    Run YOLOv11x inference on raw image bytes.

    Returns a dict:
    {
        "detected":              bool,    # True if any box >= CONFIDENCE_THRESHOLD
        "detection_count":       int,     # total number of boxes returned by model
        "best": {                         # highest-confidence detection, or None
            "confidence":        float,
            "class_id":          int,
            "class_name_raw":    str,     # raw model class name
            "damage_type":       str,     # mapped canonical label (POTHOLE, CRACK, ...)
            "severity":          str,     # LOW | MEDIUM | HIGH | CRITICAL
            "bbox":              [x1, y1, x2, y2],
        } | None,
        "all_detections":        list[dict],  # every box from model output
        "annotated_image_bytes": bytes,       # JPEG with bounding boxes drawn
        "processing_time_ms":    int,
    }
    """
    t0 = time.time()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    results = _model(image, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)[0]

    elapsed_ms = int((time.time() - t0) * 1000)

    # Collect all detections
    boxes = results.boxes
    all_detections = []
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i])
        conf = round(float(boxes.conf[i]), 4)
        xyxy = boxes.xyxy[i].tolist()
        all_detections.append({
            "class_id":    cls_id,
            "class_name":  results.names.get(cls_id, "UNKNOWN"),
            "damage_type": _map_class(cls_id, results.names),
            "confidence":  conf,
            "x1": round(xyxy[0], 1),
            "y1": round(xyxy[1], 1),
            "x2": round(xyxy[2], 1),
            "y2": round(xyxy[3], 1),
        })

    # Annotated image (ultralytics draws boxes, labels, confidences)
    annotated_np = results.plot()  # BGR numpy array
    _, buf = cv2.imencode(".jpg", annotated_np, [cv2.IMWRITE_JPEG_QUALITY, 90])
    annotated_bytes = buf.tobytes()

    if not all_detections:
        return {
            "detected": False,
            "detection_count": 0,
            "best": None,
            "all_detections": [],
            "annotated_image_bytes": annotated_bytes,
            "processing_time_ms": elapsed_ms,
        }

    # Best = highest confidence
    best_raw = max(all_detections, key=lambda d: d["confidence"])
    damage_type = _map_class(best_raw["class_id"], results.names)
    best = {
        "confidence":     best_raw["confidence"],
        "class_id":       best_raw["class_id"],
        "class_name_raw": best_raw["class_name"],
        "damage_type":    damage_type,
        "severity":       _severity(best_raw["confidence"]),
        "bbox": [best_raw["x1"], best_raw["y1"], best_raw["x2"], best_raw["y2"]],
    }

    return {
        "detected":              best_raw["confidence"] >= CONFIDENCE_THRESHOLD,
        "detection_count":       len(all_detections),
        "best":                  best,
        "all_detections":        all_detections,
        "annotated_image_bytes": annotated_bytes,
        "processing_time_ms":   elapsed_ms,
    }


def extract_video_frames(video_bytes: bytes, fps_sample: float = 1.0) -> list[bytes]:
    """
    Extract frames from a video at `fps_sample` frames per second.
    Returns a list of JPEG-encoded frame bytes.
    """
    import tempfile
    frames = []
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name
    try:
        cap = cv2.VideoCapture(tmp_path)
        vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        interval = max(1, int(vid_fps / fps_sample))
        i = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if i % interval == 0:
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frames.append(buf.tobytes())
            i += 1
        cap.release()
    finally:
        os.unlink(tmp_path)
    return frames


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

# Maps model class names / RDD dataset codes to canonical damage type labels.
# Extend this dict to match the actual class names in your fine-tuned model.
_CLASS_MAP = {
    "D00": "LONGITUDINAL CRACK",   # Linear longitudinal cracking
    "D10": "TRANSVERSE CRACK",     # Linear transverse cracking
    "D20": "ALLIGATOR CRACK",      # Fatigue / alligator cracking
    "D40": "POTHOLE",              # Potholes
    "D43": "MARKING DAMAGE",       # Crosswalk blur / road marking damage
    "D44": "MARKING DAMAGE",       # White line blur / road marking damage
}


def _map_class(cls_id: int, names: dict) -> str:
    raw = names.get(cls_id, "UNKNOWN").upper()
    return _CLASS_MAP.get(raw, raw)


def _severity(conf: float) -> str:
    if conf >= 0.85:
        return "CRITICAL"
    if conf >= 0.75:
        return "HIGH"
    if conf >= 0.65:
        return "MEDIUM"
    return "LOW"
