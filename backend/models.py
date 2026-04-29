# models.py
from sqlalchemy import Column, String, Boolean, DateTime, Float, Integer, BigInteger, Text
from sqlalchemy.sql import func
from database import Base
import uuid

def gen_uuid(): return str(uuid.uuid4())

class User(Base):
    __tablename__ = "users"
    id = Column(String, primary_key=True, default=gen_uuid)
    email = Column(String, unique=True, index=True, nullable=False)
    first_name = Column(String, nullable=False)
    last_name = Column(String, nullable=False)
    mobile = Column(String, nullable=True)
    password_hash = Column(String, nullable=False)
    is_verified = Column(Boolean, default=False, nullable=False)
    role = Column(String, default="citizen", nullable=False)
    is_banned = Column(Boolean, default=False, nullable=False)
    ban_reason = Column(String, nullable=True)
    ban_until = Column(BigInteger, nullable=True)   # epoch ms, null = permanent
    warning_count = Column(Integer, default=0, nullable=False)
    false_report_count = Column(Integer, default=0, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())


class Complaint(Base):
    __tablename__ = "complaints"
    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, nullable=False, index=True)
    user_email = Column(String, nullable=False)
    title = Column(String, nullable=False)          # uniqueness enforced at route level
    description = Column(String, nullable=True)
    damage_type = Column(String, nullable=False)
    status = Column(String, default="OPEN", nullable=False)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    media_path = Column(String, nullable=True)
    submitted_at = Column(BigInteger, nullable=False)   # epoch ms


class Survey(Base):
    __tablename__ = "surveys"
    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, nullable=False, index=True)
    user_email = Column(String, nullable=False)
    title = Column(String, nullable=False)          # uniqueness enforced at route level
    description = Column(String, nullable=True)
    course_id = Column(String, nullable=True)       # set when first chunk is uploaded
    time_of_day = Column(String, nullable=True)
    recorded_at = Column(BigInteger, nullable=True) # epoch ms
    duration_seconds = Column(Float, nullable=True)
    status = Column(String, default="OPEN", nullable=False)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    submitted_at = Column(BigInteger, nullable=False)   # epoch ms


class DetectionResult(Base):
    """Stores everything the model received (input) and returned (output) per job."""
    __tablename__ = "detection_results"
    id = Column(String, primary_key=True, default=gen_uuid)

    # Source
    source_type = Column(String, nullable=False, index=True)   # "COMPLAINT" | "SURVEY"
    source_id   = Column(String, nullable=False, index=True)

    # --- INPUT ---
    input_media_path  = Column(String, nullable=True)   # Supabase path fed to model
    frames_processed  = Column(Integer, nullable=True)  # 1 for photos, N for video
    model_version     = Column(String, nullable=False, default="yolov11x")

    # --- OUTPUT: best detection ---
    detected          = Column(Boolean, nullable=False, default=False)
    detection_count   = Column(Integer, nullable=False, default=0)
    best_confidence   = Column(Float, nullable=True)
    best_class_id     = Column(Integer, nullable=True)
    best_damage_type  = Column(String, nullable=True)   # canonical label e.g. "POTHOLE"
    best_class_raw    = Column(String, nullable=True)   # raw class name from model
    severity          = Column(String, nullable=True)   # LOW | MEDIUM | HIGH | CRITICAL
    bbox_x1           = Column(Float, nullable=True)
    bbox_y1           = Column(Float, nullable=True)
    bbox_x2           = Column(Float, nullable=True)
    bbox_y2           = Column(Float, nullable=True)

    # --- OUTPUT: full raw output ---
    all_detections_json  = Column(Text, nullable=True)  # JSON array of all boxes
    annotated_image_path = Column(String, nullable=True)  # path in detection-outputs bucket

    # --- Processing metadata ---
    processing_time_ms = Column(Integer, nullable=True)
    error_message      = Column(String, nullable=True)  # set if inference failed
    detected_at        = Column(DateTime(timezone=True), server_default=func.now())


class SurveyDamageInstance(Base):
    """
    One row per unique physical damage identified in a survey video.

    The tracker assigns a stable UUID to each real-world damage by matching
    detections across frames using GPS distance (primary) or a frame-window
    fallback when GPS is unavailable. This prevents the same pothole/crack
    from being counted multiple times just because it appears in consecutive frames.
    """
    __tablename__ = "survey_damage_instances"
    id              = Column(String, primary_key=True)          # UUID assigned by tracker
    survey_id       = Column(String, nullable=False, index=True)
    damage_type     = Column(String, nullable=False)            # canonical e.g. "POTHOLE"
    severity        = Column(String, nullable=True)             # LOW/MEDIUM/HIGH/CRITICAL
    best_confidence = Column(Float, nullable=False)
    lat             = Column(Float, nullable=True)
    lng             = Column(Float, nullable=True)
    first_seen_frame = Column(Integer, nullable=False)
    last_seen_frame  = Column(Integer, nullable=False)
    frame_count     = Column(Integer, nullable=False, default=1)  # frames this damage appeared in
    chunk_id        = Column(String, nullable=True)              # server chunk UUID
    bbox_x1         = Column(Float, nullable=True)
    bbox_y1         = Column(Float, nullable=True)
    bbox_x2         = Column(Float, nullable=True)
    bbox_y2         = Column(Float, nullable=True)
    detected_at     = Column(DateTime(timezone=True), server_default=func.now())


class Alert(Base):
    __tablename__ = "alerts"
    id          = Column(String, primary_key=True, default=gen_uuid)
    user_id     = Column(String, nullable=False, index=True)
    title       = Column(String, nullable=False)
    message     = Column(Text, nullable=False)
    source_type = Column(String, nullable=True)   # "COMPLAINT" | "SURVEY"
    source_id   = Column(String, nullable=True)
    is_read     = Column(Boolean, default=False, nullable=False)
    created_at  = Column(DateTime(timezone=True), server_default=func.now())


class AccountDeletionRequest(Base):
    __tablename__ = "account_deletion_requests"
    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, nullable=False, index=True)
    user_email = Column(String, nullable=False)
    reason = Column(String, nullable=True)
    requested_at = Column(DateTime(timezone=True), server_default=func.now())
    status = Column(String, default="PENDING", nullable=False)  # PENDING, APPROVED, REJECTED
