"""
detection_tasks.py — Background detection job runners.

Jobs are submitted to a single-worker ThreadPoolExecutor so that model
inference is never concurrent (one job at a time). FastAPI's BackgroundTasks
schedules jobs; the executor serialises them.
"""

import json
import logging
from concurrent.futures import ThreadPoolExecutor

from database import SessionLocal
from ml_inference import (
    extract_video_frames,
    is_model_loaded,
    run_inference_on_image,
)
from models import Complaint, DetectionResult, Survey
from storage import (
    COMPLAINT_BUCKET,
    DETECTION_BUCKET,
    SURVEY_BUCKET,
    _client,
    list_survey_files,
    upload_detection_image,
)

logger = logging.getLogger(__name__)

# max_workers=1 → inference jobs run serially; no concurrent model calls.
_executor = ThreadPoolExecutor(max_workers=1)

# Frames within this window that share the same damage type are treated as the
# same physical damage (the car is still passing over it). At fps_sample=1.0
# this equals seconds of suppression — 5 s ≈ 40–70 m of road at typical speed.
DEDUP_FRAME_WINDOW = 5


# ---------------------------------------------------------------------------
# Public schedule functions — called by FastAPI BackgroundTasks
# ---------------------------------------------------------------------------

def schedule_complaint_detection(complaint_id: str) -> None:
    _executor.submit(_detect_complaint, complaint_id)


def schedule_survey_detection(survey_id: str) -> None:
    _executor.submit(_detect_survey, survey_id)


# ---------------------------------------------------------------------------
# Internal job functions — run inside the thread pool
# ---------------------------------------------------------------------------

def _detect_complaint(complaint_id: str) -> None:
    if not is_model_loaded():
        logger.warning("Model not loaded — skipping detection for complaint %s", complaint_id)
        return

    db = SessionLocal()
    try:
        c = db.get(Complaint, complaint_id)
        if not c or not c.media_path:
            logger.warning("Complaint %s has no media — skipping", complaint_id)
            return

        logger.info("Starting detection for complaint %s (path=%s)", complaint_id, c.media_path)

        # Download original image from Supabase
        image_bytes = _client.storage.from_(COMPLAINT_BUCKET).download(c.media_path)

        # Run model
        r = run_inference_on_image(image_bytes)

        # Upload annotated image (non-fatal — detection result is saved even if upload fails)
        annotated_path = None
        try:
            annotated_path = f"complaints/{complaint_id}_annotated.jpg"
            upload_detection_image(r["annotated_image_bytes"], annotated_path)
        except Exception:
            logger.warning("Could not upload annotated image for complaint %s — bucket may not exist yet", complaint_id)
            annotated_path = None

        best = r["best"]
        det = DetectionResult(
            source_type="COMPLAINT",
            source_id=complaint_id,
            input_media_path=c.media_path,
            frames_processed=1,
            model_version="yolov11x",
            detected=r["detected"],
            detection_count=r["detection_count"],
            best_confidence=best["confidence"] if best else None,
            best_class_id=best["class_id"] if best else None,
            best_damage_type=best["damage_type"] if best else None,
            best_class_raw=best["class_name_raw"] if best else None,
            severity=best["severity"] if best else None,
            bbox_x1=best["bbox"][0] if best else None,
            bbox_y1=best["bbox"][1] if best else None,
            bbox_x2=best["bbox"][2] if best else None,
            bbox_y2=best["bbox"][3] if best else None,
            all_detections_json=json.dumps(r["all_detections"]),
            annotated_image_path=annotated_path,
            processing_time_ms=r["processing_time_ms"],
        )
        db.add(det)

        c.status = "APPROVED" if r["detected"] else "REJECTED"
        db.commit()

        logger.info(
            "Complaint %s → %s (detections=%d, best_conf=%.2f, time=%dms)",
            complaint_id, c.status, r["detection_count"],
            best["confidence"] if best else 0.0,
            r["processing_time_ms"],
        )

    except Exception:
        logger.exception("Detection failed for complaint %s", complaint_id)
        try:
            # Save an error row so the admin can see something went wrong
            _save_error_result(db, "COMPLAINT", complaint_id)
            c = db.get(Complaint, complaint_id)
            if c:
                c.status = "OPEN"  # revert to OPEN so admin can retry manually
            db.commit()
        except Exception:
            db.rollback()
    finally:
        db.close()


def _detect_survey(survey_id: str) -> None:
    if not is_model_loaded():
        logger.warning("Model not loaded — skipping detection for survey %s", survey_id)
        return

    db = SessionLocal()
    try:
        s = db.get(Survey, survey_id)
        if not s:
            logger.warning("Survey %s not found", survey_id)
            return

        logger.info("Starting detection for survey %s (user=%s)", survey_id, s.user_id)

        chunk_paths = list_survey_files(s.user_id, survey_id)
        video_paths = [p for p in chunk_paths if p.endswith((".mp4", ".mov", ".avi"))]

        if not video_paths:
            logger.warning("Survey %s has no video chunks — marking REJECTED", survey_id)
            _save_no_detection_result(db, "SURVEY", survey_id,
                                      input_path=f"{s.user_id}/{survey_id}/", frames=0)
            s.status = "REJECTED"
            db.commit()
            return

        all_detections_agg = []  # unique damage instances across the whole survey
        best_overall = None
        best_annotated_bytes = None
        frame_count = 0
        global_frame_idx = 0
        # damage_type → last global frame index where that type was counted
        _last_seen: dict[str, int] = {}

        for path in video_paths:
            logger.info("  Processing chunk: %s", path)
            video_bytes = _client.storage.from_(SURVEY_BUCKET).download(path)
            frames = extract_video_frames(video_bytes, fps_sample=1.0)

            for idx, frame_bytes in enumerate(frames):
                frame_count += 1
                global_frame_idx += 1
                r = run_inference_on_image(frame_bytes)

                for d in r["all_detections"]:
                    d["chunk"] = path
                    d["frame_idx"] = idx

                    # Cross-frame dedup: suppress re-counting the same damage type
                    # if it was already detected within DEDUP_FRAME_WINDOW frames.
                    dtype = d.get("damage_type", d["class_name"])
                    last = _last_seen.get(dtype, -(DEDUP_FRAME_WINDOW + 1))
                    if global_frame_idx - last > DEDUP_FRAME_WINDOW:
                        all_detections_agg.append(d)
                        _last_seen[dtype] = global_frame_idx

                if r["detected"] and r["best"]:
                    if (best_overall is None or
                            r["best"]["confidence"] > best_overall["confidence"]):
                        best_overall = r["best"]
                        best_annotated_bytes = r["annotated_image_bytes"]

        # Upload best annotated frame (non-fatal)
        annotated_path = None
        if best_annotated_bytes:
            try:
                annotated_path = f"surveys/{survey_id}_best_frame_annotated.jpg"
                upload_detection_image(best_annotated_bytes, annotated_path)
            except Exception:
                logger.warning("Could not upload annotated image for survey %s — bucket may not exist yet", survey_id)
                annotated_path = None

        detected = best_overall is not None
        det = DetectionResult(
            source_type="SURVEY",
            source_id=survey_id,
            input_media_path=f"{s.user_id}/{survey_id}/",
            frames_processed=frame_count,
            model_version="yolov11x",
            detected=detected,
            detection_count=len(all_detections_agg),
            best_confidence=best_overall["confidence"] if best_overall else None,
            best_class_id=best_overall["class_id"] if best_overall else None,
            best_damage_type=best_overall["damage_type"] if best_overall else None,
            best_class_raw=best_overall["class_name_raw"] if best_overall else None,
            severity=best_overall["severity"] if best_overall else None,
            bbox_x1=best_overall["bbox"][0] if best_overall else None,
            bbox_y1=best_overall["bbox"][1] if best_overall else None,
            bbox_x2=best_overall["bbox"][2] if best_overall else None,
            bbox_y2=best_overall["bbox"][3] if best_overall else None,
            all_detections_json=json.dumps(all_detections_agg),
            annotated_image_path=annotated_path,
        )
        db.add(det)
        s.status = "APPROVED" if detected else "REJECTED"
        db.commit()

        logger.info(
            "Survey %s → %s (%d chunks, %d frames, %d unique detections, best_conf=%.2f)",
            survey_id, s.status, len(video_paths), frame_count,
            len(all_detections_agg),
            best_overall["confidence"] if best_overall else 0.0,
        )

    except Exception:
        logger.exception("Detection failed for survey %s", survey_id)
        try:
            _save_error_result(db, "SURVEY", survey_id)
            s = db.get(Survey, survey_id)
            if s:
                s.status = "OPEN"  # revert so admin can retry
            db.commit()
        except Exception:
            db.rollback()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_error_result(db, source_type: str, source_id: str) -> None:
    det = DetectionResult(
        source_type=source_type,
        source_id=source_id,
        model_version="yolov11x",
        detected=False,
        detection_count=0,
        error_message="Inference failed — check server logs",
    )
    db.add(det)


def _save_no_detection_result(db, source_type: str, source_id: str,
                               input_path: str = "", frames: int = 0) -> None:
    det = DetectionResult(
        source_type=source_type,
        source_id=source_id,
        input_media_path=input_path,
        frames_processed=frames,
        model_version="yolov11x",
        detected=False,
        detection_count=0,
        all_detections_json="[]",
    )
    db.add(det)
