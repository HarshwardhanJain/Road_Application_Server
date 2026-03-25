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
    role: str = "user"


# ── Complaints ────────────────────────────────────────────────────────────────
class ComplaintIn(BaseModel):
    title: str
    description: str | None = None
    damageType: str
    latitude: float | None = None
    longitude: float | None = None
    submittedAt: int | None = None   # epoch ms from app; server fills if absent

class ComplaintOut(BaseModel):
    id: str
    title: str
    description: str | None
    damageType: str
    status: str
    latitude: float | None
    longitude: float | None
    submittedAt: int
    submittedBy: str

class UpdateComplaintStatusIn(BaseModel):
    status: str


# ── Admin ─────────────────────────────────────────────────────────────────────
class AdminComplaintOut(BaseModel):
    id: str
    title: str
    description: str | None
    damageType: str
    status: str
    submittedBy: str
    submittedAt: int
    latitude: float | None
    longitude: float | None
    hasPhoto: bool = False

class AdminUserOut(BaseModel):
    id: str
    name: str
    email: str
    role: str
    reportCount: int
    falseReportCount: int
    warningCount: int
    isBanned: bool
    banReason: str | None
    banUntilMs: int | None = None

class BanUserIn(BaseModel):
    reason: str
    isPermanent: bool = True
    banUntilMs: int | None = None

class WarnUserIn(BaseModel):
    reason: str

class MessageOut(BaseModel):
    message: str

class ChunkOut(BaseModel):
    chunkId: str
    message: str
