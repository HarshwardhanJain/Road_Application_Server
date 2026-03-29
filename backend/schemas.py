# schemas.py
from pydantic import BaseModel, EmailStr, Field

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
