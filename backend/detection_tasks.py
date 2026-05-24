"""
detection_tasks.py — Background detection job runners.

Jobs are submitted to a single-worker ThreadPoolExecutor so that model
inference is never concurrent (one job at a time). FastAPI's BackgroundTasks
schedules jobs; the executor serialises them.
"""

import json
import logging
import math
import time
import uuid as _uuid_mod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from database import SessionLocal
from ml_inference import (
    is_model_loaded,
    process_video,
    run_inference_on_image,
)
from models import Alert, Complaint, DetectionResult, Survey, SurveyDamageInstance, User
from storage import (
    COMPLAINT_BUCKET,
    DETECTION_BUCKET,
    SURVEY_BUCKET,
    SURVEY_GPS_BUCKET,
    _client,
    list_survey_files,
    list_survey_gps_files,
    upload_detection_image,
    upload_detection_video,
)

logger = logging.getLogger(__name__)

# max_workers=1 → inference jobs run serially; no concurrent model calls.
_executor = ThreadPoolExecutor(max_workers=1)

# ---------------------------------------------------------------------------
# Damage instance tracker
# ---------------------------------------------------------------------------
# Two detections are treated as the same physical damage if they share the
# same damage_type AND either:
#   (a) GPS available → centres are within GPS_MATCH_METERS of each other
#   (b) GPS unavailable → they appear within FRAME_MATCH_WINDOW consecutive frames
#
# Within a single frame, multiple boxes of the same type are always separate
# instances (e.g. two distinct potholes visible at the same moment).

GPS_MATCH_METERS   = 15   # ~one car length of tolerance
FRAME_MATCH_WINDOW = 15   # fallback: 15 s at fps_sample=1.0 ≈ 100–180 m


def _haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Straight-line distance in metres between two GPS coordinates."""
    R = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


@dataclass
class _DamageTrack:
    id:               str
    damage_type:      str
    best_confidence:  float
    lat:              float | None
    lng:              float | None
    first_seen_frame: int
    last_seen_frame:  int
    frame_count:      int
    chunk_id:         str | None
    bbox:             list   # [x1, y1, x2, y2] of the highest-confidence frame

    def matches(self, damage_type: str, lat, lng, frame_idx: int) -> bool:
        if self.damage_type != damage_type:
            return False
        # Two detections in the SAME frame are always distinct physical damages.
        if self.last_seen_frame == frame_idx:
            return False
        # GPS-based match (most reliable for a moving camera).
        if (lat is not None and lng is not None
                and self.lat is not None and self.lng is not None):
            return _haversine_m(self.lat, self.lng, lat, lng) < GPS_MATCH_METERS
        # Frame-window fallback when GPS is missing.
        return (frame_idx - self.last_seen_frame) <= FRAME_MATCH_WINDOW

    def update(self, confidence: float, lat, lng, frame_idx: int, bbox: list) -> None:
        self.last_seen_frame = frame_idx
        self.frame_count += 1
        if confidence > self.best_confidence:
            self.best_confidence = confidence
            self.bbox = bbox
            if lat is not None:
                self.lat = lat
            if lng is not None:
                self.lng = lng


class DamageTracker:
    """Assigns a stable UUID to each unique physical damage across all frames."""

    def __init__(self) -> None:
        self._tracks: list[_DamageTrack] = []

    def add_or_update(
        self,
        damage_type: str,
        confidence: float,
        lat,
        lng,
        frame_idx: int,
        chunk_id: str | None,
        bbox: list,
    ) -> str:
        """Return the instance UUID for this detection (existing or newly created)."""
        for track in self._tracks:
            if track.matches(damage_type, lat, lng, frame_idx):
                track.update(confidence, lat, lng, frame_idx, bbox)
                return track.id
        # No match → new physical damage instance.
        t = _DamageTrack(
            id=str(_uuid_mod.uuid4()),
            damage_type=damage_type,
            best_confidence=confidence,
            lat=lat,
            lng=lng,
            first_seen_frame=frame_idx,
            last_seen_frame=frame_idx,
            frame_count=1,
            chunk_id=chunk_id,
            bbox=bbox,
        )
        self._tracks.append(t)
        return t.id

    def instances(self) -> list[_DamageTrack]:
        return self._tracks


# ---------------------------------------------------------------------------
# Groq alert helper — runs synchronously inside the thread pool
# ---------------------------------------------------------------------------

def _groq_rejection_message(source_type: str, title: str) -> str:
    """Return a 1-2 sentence rejection explanation generated by Groq."""
    try:
        import httpx
        from settings import settings
        prompt = (
            f"A citizen submitted a road damage {source_type.lower()} titled '{title}'. "
            "Our AI model analysed it and found no road damage. "
            "Write a single short sentence (max 20 words) telling the user their submission was rejected "
            "because no road damage was detected, and suggest they retake with better visibility or angle."
        )
        with httpx.Client(verify=False, timeout=15.0) as client:
            resp = client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 60,
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        logger.warning("Groq alert generation failed: %s", e)
        return "Your submission was rejected — no road damage detected. Please retake with clearer visibility."


def _create_rejection_alert(db, user_id: str, source_type: str, source_id: str, title: str) -> None:
    message = _groq_rejection_message(source_type, title)
    db.add(Alert(
        user_id     = user_id,
        title       = f"{source_type.capitalize()} Rejected",
        message     = message,
        source_type = source_type,
        source_id   = source_id,
    ))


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

        c.status = "IN_REVIEW"
        db.commit()

        # Download original image from Supabase (retry on transient HTTP/2 disconnects)
        for _attempt in range(3):
            try:
                image_bytes = _client.storage.from_(COMPLAINT_BUCKET).download(c.media_path)
                break
            except Exception as _dl_exc:
                if _attempt == 2:
                    raise
                logger.warning("Download attempt %d failed for complaint %s: %s — retrying", _attempt + 1, complaint_id, _dl_exc)
                time.sleep(2 ** _attempt)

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
        if not r["detected"]:
            user = db.get(User, c.user_id)
            if user:
                user.false_report_count = (user.false_report_count or 0) + 1
            _create_rejection_alert(db, c.user_id, "COMPLAINT", complaint_id, c.title)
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

        # ── Step 1: download all video chunks ───────────────────────────────
        chunk_paths = list_survey_files(s.user_id, survey_id)
        video_paths = [p for p in chunk_paths if p.endswith((".mp4", ".mov", ".avi"))]

        if not video_paths:
            logger.warning("Survey %s has no video chunks — marking REJECTED", survey_id)
            _save_no_detection_result(db, "SURVEY", survey_id,
                                      input_path=f"{s.user_id}/{survey_id}/", frames=0)
            s.status = "REJECTED"
            user = db.get(User, s.user_id)
            if user:
                user.false_report_count = (user.false_report_count or 0) + 1
            _create_rejection_alert(db, s.user_id, "SURVEY", survey_id, s.title)
            db.commit()
            return

        downloaded: list[tuple[str, bytes]] = []  # (storage_path, video_bytes)
        for path in video_paths:
            for _attempt in range(3):
                try:
                    video_bytes = _client.storage.from_(SURVEY_BUCKET).download(path)
                    downloaded.append((path, video_bytes))
                    logger.info("  Downloaded chunk: %s (%d bytes)", path, len(video_bytes))
                    break
                except Exception as _dl_exc:
                    if _attempt == 2:
                        logger.exception("  Could not download chunk %s after 3 attempts — skipping", path)
                    else:
                        logger.warning("  Download attempt %d failed for chunk %s: %s — retrying", _attempt + 1, path, _dl_exc)
                        time.sleep(2 ** _attempt)

        if not downloaded:
            logger.warning("Survey %s — all chunk downloads failed", survey_id)
            _save_error_result(db, "SURVEY", survey_id)
            s.status = "OPEN"
            db.commit()
            return

        # ── Step 1b: download GPS files, keyed by server chunk UUID ─────────
        # GPS filenames: {chunk_uuid}_gps.json  (chunk_uuid = first 36 chars of video filename)
        gps_by_chunk: dict[str, list[dict]] = {}
        try:
            for gps_path in list_survey_gps_files(s.user_id, survey_id):
                gps_filename = gps_path.split("/")[-1]
                if gps_filename.endswith("_gps.json"):
                    chunk_uuid = gps_filename[: -len("_gps.json")]
                    try:
                        pts = json.loads(_client.storage.from_(SURVEY_GPS_BUCKET).download(gps_path))
                        gps_by_chunk[chunk_uuid] = sorted(pts, key=lambda p: p.get("timestamp", 0))
                        logger.info("  GPS for chunk %s: %d points", chunk_uuid, len(pts))
                    except Exception:
                        logger.exception("  Could not load GPS file %s", gps_path)
        except Exception:
            logger.exception("  Could not list GPS files for survey %s — detections will have no coordinates", survey_id)

        # ── Step 2: run model on every chunk ────────────────────────────────
        all_detections_agg = []   # ALL raw detections, each tagged with instance_id
        best_overall       = None
        frame_count        = 0
        global_frame_idx   = 0
        tracker            = DamageTracker()
        annotated_videos: list[tuple[str, bytes]] = []  # (upload_path, annotated_bytes)

        # FRAME_STEP mirrors the offline Single_Video_Prediction.py script.
        # Every 3rd frame is inferred; the rest are written through unannotated.
        # GPS timestamp correlation: frame_idx / vid_fps ≈ seconds into the chunk.
        FRAME_STEP = 1

        for path, video_bytes in downloaded:
            logger.info("  Analysing chunk: %s", path)

            chunk_filename    = path.split("/")[-1]
            server_chunk_uuid = chunk_filename[:36]
            chunk_gps         = gps_by_chunk.get(server_chunk_uuid, [])
            first_gps_ts      = chunk_gps[0]["timestamp"] if chunk_gps else None

            base_name = chunk_filename
            for ext in (".mov", ".avi", ".mkv", ".MP4", ".MOV", ".AVI"):
                if base_name.endswith(ext):
                    base_name = base_name[: -len(ext)] + ".mp4"
                    break
            if not base_name.endswith(".mp4"):
                base_name += ".mp4"

            # Single pass: annotate video + collect per-frame detections together
            try:
                ann_bytes, frame_detections = process_video(video_bytes, frame_step=FRAME_STEP)
            except Exception:
                logger.exception("  Could not process chunk %s — skipping", path)
                continue

            annotated_videos.append((f"surveys/{survey_id}/annotated_{base_name}", ann_bytes))
            logger.info("  Processed chunk: %d inferred frames, annotated video %d bytes",
                        len(frame_detections), len(ann_bytes))

            for frame_idx, detections in frame_detections:
                frame_count      += 1
                global_frame_idx += 1

                # GPS correlation: frame_idx / 30fps ≈ seconds offset into chunk
                gps_lat, gps_lng = None, None
                if first_gps_ts and chunk_gps:
                    estimated_ts = first_gps_ts + int((frame_idx / 30.0) * 1000)
                    nearest = min(chunk_gps, key=lambda p: abs(p.get("timestamp", 0) - estimated_ts))
                    gps_lat = nearest.get("lat")
                    gps_lng = nearest.get("lng")

                for d in detections:
                    bbox = [d["x1"], d["y1"], d["x2"], d["y2"]]
                    instance_id = tracker.add_or_update(
                        damage_type=d.get("damage_type", d["class_name"]),
                        confidence=d["confidence"],
                        lat=gps_lat,
                        lng=gps_lng,
                        frame_idx=global_frame_idx,
                        chunk_id=server_chunk_uuid,
                        bbox=bbox,
                    )
                    d["instance_id"]     = instance_id
                    d["chunk"]           = path
                    d["server_chunk_id"] = server_chunk_uuid
                    d["frame_idx"]       = frame_idx
                    d["lat"]             = gps_lat
                    d["lng"]             = gps_lng
                    all_detections_agg.append(d)

                    best_conf = d["confidence"]
                    if best_overall is None or best_conf > best_overall["confidence"]:
                        best_overall = {
                            "confidence":     best_conf,
                            "class_id":       d["class_id"],
                            "class_name_raw": d["class_name"],
                            "damage_type":    d.get("damage_type", d["class_name"]),
                            "severity":       d.get("severity"),
                            "bbox":           bbox,
                        }

        # ── Step 3: upload annotated videos to detection-outputs bucket ──────
        for ann_path, ann_bytes in annotated_videos:
            uploaded = False
            for attempt in range(2):  # retry once on connection reset
                try:
                    upload_detection_video(ann_bytes, ann_path)
                    logger.info("  Uploaded annotated video: %s", ann_path)
                    uploaded = True
                    break
                except Exception as e:
                    if attempt == 0:
                        logger.warning("  Annotated video upload attempt 1 failed (%s), retrying…", e)
                    else:
                        logger.exception("  Could not upload annotated video %s", ann_path)

        unique_instances = tracker.instances()
        detected = best_overall is not None
        det = DetectionResult(
            source_type="SURVEY",
            source_id=survey_id,
            input_media_path=f"{s.user_id}/{survey_id}/",
            frames_processed=frame_count,
            model_version="yolov11x",
            detected=detected,
            # detection_count = unique physical damages, not raw frame-level detections
            detection_count=len(unique_instances),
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
            annotated_image_path=None,
        )
        db.add(det)

        # ── Save one SurveyDamageInstance row per unique physical damage ─────
        from ml_inference import _severity
        for inst in unique_instances:
            db.add(SurveyDamageInstance(
                id=inst.id,
                survey_id=survey_id,
                damage_type=inst.damage_type,
                severity=_severity(inst.best_confidence),
                best_confidence=inst.best_confidence,
                lat=inst.lat,
                lng=inst.lng,
                first_seen_frame=inst.first_seen_frame,
                last_seen_frame=inst.last_seen_frame,
                frame_count=inst.frame_count,
                chunk_id=inst.chunk_id,
                bbox_x1=inst.bbox[0] if inst.bbox else None,
                bbox_y1=inst.bbox[1] if inst.bbox else None,
                bbox_x2=inst.bbox[2] if inst.bbox else None,
                bbox_y2=inst.bbox[3] if inst.bbox else None,
            ))

        s.status = "APPROVED" if detected else "REJECTED"
        if not detected:
            user = db.get(User, s.user_id)
            if user:
                user.false_report_count = (user.false_report_count or 0) + 1
            _create_rejection_alert(db, s.user_id, "SURVEY", survey_id, s.title)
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
