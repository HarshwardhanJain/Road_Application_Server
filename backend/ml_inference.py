"""
ml_inference.py — YOLOv11x road damage detection inference module.

The model singleton is loaded once at server startup via load_model().
All inference runs through run_inference_on_image() which returns a
comprehensive result dict with every detection, the best detection,
the annotated image bytes, and timing info.
"""

import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).parent.parent / "detection_model_v2.pt"
CONFIDENCE_THRESHOLD = 0.60
IOU_THRESHOLD        = 0.95  # NMS IoU threshold — boxes overlapping > 95% are suppressed
INFERENCE_IMGSZ      = 1280  # larger than the default 640 — better for thin cracks / small damage

_model  = None   # ultralytics YOLO singleton — set once at startup
_device = "cpu"  # "cuda" when a GPU is available, "cpu" otherwise


def load_model() -> None:
    """Load YOLOv11x model into memory. Call once at server startup."""
    global _model, _device
    if not MODEL_PATH.exists():
        logger.error("detection_model.pt not found at %s — inference disabled", MODEL_PATH)
        return
    try:
        import torch
        if torch.cuda.is_available():
            _device = "cuda"
            logger.info("CUDA GPU detected: %s — inference will run on GPU", torch.cuda.get_device_name(0))
        else:
            _device = "cpu"
            logger.info("No CUDA GPU detected — inference will run on CPU")

        from ultralytics import YOLO
        _model = YOLO(str(MODEL_PATH))
        # Warm-up pass so the first real inference isn't penalised by JIT compilation
        _model(np.zeros((640, 640, 3), dtype=np.uint8),
               device=_device, imgsz=INFERENCE_IMGSZ, verbose=False)
        logger.info("YOLOv11x model loaded successfully from %s (device=%s, imgsz=%d)",
                    MODEL_PATH, _device, INFERENCE_IMGSZ)
        logger.info("Model classes: %s", _model.names)
    except Exception:
        logger.exception("Failed to load YOLOv11x model — inference disabled")
        _model = None


def is_model_loaded() -> bool:
    return _model is not None


def run_inference_on_image(image_bytes: bytes) -> dict:
    """Run YOLOv11x inference on raw image bytes (JPEG/PNG/etc)."""
    t0 = time.time()
    arr = np.frombuffer(image_bytes, np.uint8)
    frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    result = _infer_on_frame(frame_bgr)
    result["processing_time_ms"] = int((time.time() - t0) * 1000)
    return result


def _infer_on_frame(frame_bgr: np.ndarray) -> dict:
    """
    Core inference on a BGR numpy array (no JPEG encode/decode round-trip).

    Returns the standard result dict (processing_time_ms is 0 — caller fills it).
    """
    t0 = time.time()

    # Ultralytics expects RGB; pass the numpy array directly — no re-encoding.
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = _model(
        frame_rgb,
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        imgsz=INFERENCE_IMGSZ,
        device=_device,
        verbose=False,
    )[0]

    elapsed_ms = int((time.time() - t0) * 1000)

    boxes = results.boxes
    all_detections = []
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i])
        conf   = round(float(boxes.conf[i]), 4)
        xyxy   = boxes.xyxy[i].tolist()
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

    # Annotated image
    annotated_np = results.plot()  # BGR
    _, buf = cv2.imencode(".jpg", annotated_np, [cv2.IMWRITE_JPEG_QUALITY, 92])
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

    best_raw = max(all_detections, key=lambda d: d["confidence"])
    best = {
        "confidence":     best_raw["confidence"],
        "class_id":       best_raw["class_id"],
        "class_name_raw": best_raw["class_name"],
        "damage_type":    _map_class(best_raw["class_id"], results.names),
        "severity":       _severity(best_raw["confidence"]),
        "bbox": [best_raw["x1"], best_raw["y1"], best_raw["x2"], best_raw["y2"]],
    }

    return {
        "detected":              True,
        "detection_count":       len(all_detections),
        "best":                  best,
        "all_detections":        all_detections,
        "annotated_image_bytes": annotated_bytes,
        "processing_time_ms":    elapsed_ms,
    }


def annotate_video(video_bytes: bytes, fps_sample: float = 1.0) -> bytes:
    """
    Produce an annotated copy of the video with bounding boxes drawn on frames
    where damage is detected. Model runs at fps_sample (default 1fps) for
    efficiency; all other frames are written through unannotated.
    Returns MP4 bytes of the annotated video.
    """
    import tempfile, os
    cap    = None
    writer = None
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_in:
        tmp_in.write(video_bytes)
        tmp_in_path = tmp_in.name
    tmp_out_path = tmp_in_path + "_ann.mp4"
    try:
        cap = cv2.VideoCapture(tmp_in_path)
        if not cap.isOpened():
            raise RuntimeError(f"cv2.VideoCapture failed to open video ({len(video_bytes)} bytes)")

        vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width == 0 or height == 0:
            raise RuntimeError(f"Video has invalid dimensions {width}x{height}")

        # Try codecs in descending preference.
        # mp4v first — works everywhere without external DLLs.
        # avc1 last — requires openh264 on Windows; fine on Linux.
        writer = None
        for fourcc_str in ("mp4v", "XVID", "avc1"):
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            w = cv2.VideoWriter(tmp_out_path, fourcc, vid_fps, (width, height))
            if w.isOpened():
                writer = w
                logger.info("annotate_video: using codec %s (%dx%d @ %.1ffps)", fourcc_str, width, height, vid_fps)
                break
            w.release()
        if writer is None:
            raise RuntimeError("No usable VideoWriter codec found (tried mp4v, XVID, avc1)")

        interval  = max(1, int(vid_fps / fps_sample))
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % interval == 0:
                # Pass the raw BGR numpy array — no JPEG encode/decode loss.
                r = _infer_on_frame(frame)
                if r["detected"]:
                    ann = cv2.imdecode(
                        np.frombuffer(r["annotated_image_bytes"], np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                    writer.write(ann)
                else:
                    writer.write(frame)
            else:
                writer.write(frame)
            frame_idx += 1

        cap.release();    cap    = None
        writer.release(); writer = None

        out_size = os.path.getsize(tmp_out_path)
        if out_size == 0:
            raise RuntimeError("VideoWriter produced an empty output file — codec wrote nothing")

        with open(tmp_out_path, "rb") as f:
            return f.read()
    finally:
        if cap    is not None: cap.release()
        if writer is not None: writer.release()
        if os.path.exists(tmp_in_path):  os.unlink(tmp_in_path)
        if os.path.exists(tmp_out_path): os.unlink(tmp_out_path)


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
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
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
