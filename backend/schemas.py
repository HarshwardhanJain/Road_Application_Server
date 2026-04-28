# schemas.py
from pydantic import BaseModel, EmailStr, Field
from typing import Any

class RegisterIn(BaseModel):
    first_name: str = Field(min_length=1, max_length=50)
    last_name: str = Field(min_length=1, max_length=50)
    mobile: str | None = None
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)

class RegisterOut(BaseModel):
    id: str
    email: EmailStr
    name: str
    is_verified: bool

class LoginIn(BaseModel):
    email: EmailStr
    password: str
    remember_me: bool = True

class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int

class MeOut(BaseModel):
    id: str
    email: EmailStr
    name: str
    role: str = "citizen"
    mobile: str | None = None

class UpdateProfileIn(BaseModel):
    first_name: str | None = Field(default=None, min_length=1, max_length=50)
    last_name: str | None = Field(default=None, min_length=1, max_length=50)
    mobile: str | None = None


# ── Detection results ─────────────────────────────────────────────────────────

class DamageTypeBreakdown(BaseModel):
    damage_type: str
    count: int           # unique instances of this damage type (dedup-based)
    avg_confidence: float
    # Proximity severity: max across all instances of this type (2 m radius rule)
    proximity_severity: str | None = None

class DetectionResultOut(BaseModel):
    detected: bool
    detection_count: int
    avg_confidence: float | None = None              # mean confidence across all instances
    damage_breakdown: list[DamageTypeBreakdown] | None = None   # per-type summary
    # kept for backward-compat (complaints still use these single-best fields)
    best_confidence: float | None = None
    best_damage_type: str | None = None
    severity: str | None = None
    # Proximity severity: count of complaints + survey damages within 2 m radius
    proximity_severity: str | None = None
    bbox: list[float] | None = None
    annotated_image_url: str | None = None
    all_detections: list[dict[str, Any]] | None = None
    frames_processed: int | None = None
    processing_time_ms: int | None = None
    detected_at: int | None = None           # epoch ms


# ── Complaints ────────────────────────────────────────────────────────────────

class ComplaintListItem(BaseModel):
    """Minimal view shown in the submissions list."""
    id: str
    title: str
    description: str | None
    submitted_at: int

class ComplaintDetailOut(BaseModel):
    """Full detail shown when a complaint is expanded."""
    id: str
    title: str
    description: str | None
    damage_type: str
    status: str
    latitude: float | None
    longitude: float | None
    submitted_at: int
    submitted_by: str
    media_url: str | None
    detection: DetectionResultOut | None = None

class UpdateComplaintStatusIn(BaseModel):
    status: str


# ── Admin ─────────────────────────────────────────────────────────────────────

class AdminComplaintOut(BaseModel):
    id: str
    title: str
    description: str | None
    damage_type: str
    status: str
    submitted_by: str
    submitted_at: int
    latitude: float | None
    longitude: float | None
    has_photo: bool = False
    media_url: str | None = None
    detection: DetectionResultOut | None = None

class AdminUserOut(BaseModel):
    id: str
    name: str
    email: str
    role: str
    report_count: int
    false_report_count: int
    warning_count: int
    is_banned: bool
    ban_reason: str | None
    ban_until_ms: int | None = None

class BanUserIn(BaseModel):
    reason: str
    is_permanent: bool = True
    ban_until_ms: int | None = None

class WarnUserIn(BaseModel):
    reason: str

class MessageOut(BaseModel):
    message: str

class ChunkOut(BaseModel):
    chunk_id: str
    message: str

class AdminSurveyOut(BaseModel):
    id: str
    title: str
    description: str | None
    submitted_by: str
    submitted_at: int
    status: str
    has_video: bool
    detection: DetectionResultOut | None = None


# ── Surveys ───────────────────────────────────────────────────────────────────

class SurveyIn(BaseModel):
    title: str = Field(min_length=1)
    description: str | None = None
    time_of_day: str | None = None
    latitude: float | None = None
    longitude: float | None = None

class SurveyListItem(BaseModel):
    """Minimal view shown in the surveys list."""
    id: str
    title: str
    description: str | None
    submitted_at: int

class SurveyDetailOut(BaseModel):
    """Full detail shown when a survey is expanded."""
    id: str
    title: str
    description: str | None
    course_id: str | None
    time_of_day: str | None
    status: str
    latitude: float | None
    longitude: float | None
    submitted_at: int


# ── Account deletion ──────────────────────────────────────────────────────────

class AccountDeletionRequestIn(BaseModel):
    reason: str | None = None

class AdminDeletionRequestOut(BaseModel):
    id: str
    user_id: str
    user_email: str
    reason: str | None
    requested_at: str       # ISO datetime string
    status: str


# ── Analytics ─────────────────────────────────────────────────────────────────

class AnalyticsTimelinePoint(BaseModel):
    period: str         # "2026-01" (month), "2026-01-07" (day/week)
    complaints: int
    surveys: int

class DamageBreakdownPoint(BaseModel):
    period: str
    damage_type: str
    count: int

class SeverityTrendPoint(BaseModel):
    period: str
    severity: str   # LOW | MEDIUM | HIGH | CRITICAL
    count: int


# ── Reports ───────────────────────────────────────────────────────────────────

class ReportGenerateIn(BaseModel):
    from_ms: int
    to_ms: int
    damage_type: str | None = None
    include_ai: bool = True

class ReportGenerateOut(BaseModel):
    report_text: str
    stats: dict
