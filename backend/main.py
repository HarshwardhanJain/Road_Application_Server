# main.py
import os
import time
import uuid
import shutil
from fastapi import FastAPI, Depends, HTTPException, status, UploadFile, File, Form
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import jwt, JWTError
from sqlalchemy.orm import Session
from database import Base, engine, get_db
from models import User, Complaint
from schemas import (
    RegisterIn, RegisterOut, LoginIn, TokenOut, MeOut,
    ComplaintOut, UpdateComplaintStatusIn,
    AdminComplaintOut, AdminUserOut, BanUserIn, WarnUserIn, MessageOut,
    ChunkOut
)
from auth import hash_password, verify_password, create_access_token
from settings import settings
from typing import List

app = FastAPI(title="Road Damage API")
Base.metadata.create_all(bind=engine)
bearer = HTTPBearer()

MEDIA_DIR = "media"
SURVEYS_DIR = "surveys"
os.makedirs(MEDIA_DIR, exist_ok=True)
os.makedirs(SURVEYS_DIR, exist_ok=True)


# ── Auth helpers ──────────────────────────────────────────────────────────────

def get_current_user(creds: HTTPAuthorizationCredentials = Depends(bearer),
                     db: Session = Depends(get_db)) -> User:
    token = creds.credentials
    try:
        payload = jwt.decode(token, settings.JWT_SECRET, algorithms=[settings.JWT_ALG])
        user_id: str = payload.get("sub")
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")
    if user.is_banned:
        raise HTTPException(
            status_code=403,
            detail={
                "code": "USER_BANNED",
                "ban_until": user.ban_until,
                "is_permanent": user.ban_until is None,
                "reason": user.ban_reason or ""
            }
        )
    return user

def require_admin(current: User = Depends(get_current_user)) -> User:
    if current.role != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return current


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


# ── Auth ──────────────────────────────────────────────────────────────────────

@app.post("/auth/register", response_model=RegisterOut, status_code=201)
def register(body: RegisterIn, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == body.email).first():
        raise HTTPException(400, "Email already registered")
    user = User(
        email=body.email,
        first_name=body.first_name,
        last_name=body.last_name,
        mobile=body.mobile,
        password_hash=hash_password(body.password),
        is_verified=False
    )
    db.add(user); db.commit(); db.refresh(user)
    return {"id": user.id, "email": user.email, "name": f"{user.first_name} {user.last_name}", "is_verified": user.is_verified}

@app.post("/auth/login", response_model=TokenOut)
def login(body: LoginIn, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == body.email).first()
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Invalid credentials")
    token, minutes = create_access_token(user.id)
    return {"access_token": token, "expires_in": minutes * 60}

@app.get("/users/me", response_model=MeOut)
def me(current: User = Depends(get_current_user)):
    return {"id": current.id, "email": current.email, "name": f"{current.first_name} {current.last_name}", "role": current.role}


# ── Complaints ────────────────────────────────────────────────────────────────

@app.post("/complaints", response_model=ComplaintOut, status_code=201)
def submit_complaint(
    title: str = Form(...),
    description: str = Form(""),
    damageType: str = Form(...),
    latitude: float = Form(None),
    longitude: float = Form(None),
    submittedAt: int = Form(None),
    photo: UploadFile = File(None),
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    media_path = None
    if photo and photo.filename:
        dest = os.path.join(MEDIA_DIR, f"{int(time.time()*1000)}_{photo.filename}")
        with open(dest, "wb") as f:
            shutil.copyfileobj(photo.file, f)
        media_path = dest

    complaint = Complaint(
        user_id=current.id,
        user_email=current.email,
        title=title,
        description=description,
        damage_type=damageType,
        latitude=latitude,
        longitude=longitude,
        media_path=media_path,
        submitted_at=submittedAt or int(time.time() * 1000)
    )
    db.add(complaint); db.commit(); db.refresh(complaint)
    return _complaint_out(complaint, current)

@app.get("/complaints", response_model=List[ComplaintOut])
def list_complaints(current: User = Depends(get_current_user), db: Session = Depends(get_db)):
    complaints = db.query(Complaint).filter(Complaint.user_id == current.id).all()
    return [_complaint_out(c, current) for c in complaints]

def _complaint_out(c: Complaint, user: User) -> dict:
    return {
        "id": c.id,
        "title": c.title,
        "description": c.description,
        "damageType": c.damage_type,
        "status": c.status,
        "latitude": c.latitude,
        "longitude": c.longitude,
        "submittedAt": c.submitted_at,
        "submittedBy": user.email
    }


# ── Admin: Complaints ─────────────────────────────────────────────────────────

@app.get("/admin/complaints", response_model=List[AdminComplaintOut])
def admin_list_complaints(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    complaints = db.query(Complaint).all()
    return [_admin_complaint_out(c, db) for c in complaints]

@app.patch("/admin/complaints/{complaint_id}/status", response_model=MessageOut)
def admin_update_complaint_status(
    complaint_id: str,
    body: UpdateComplaintStatusIn,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    complaint = db.get(Complaint, complaint_id)
    if not complaint:
        raise HTTPException(404, "Complaint not found")
    complaint.status = body.status
    if body.status == "REJECTED":
        user = db.get(User, complaint.user_id)
        if user:
            user.false_report_count = (user.false_report_count or 0) + 1
    db.commit()
    return {"message": "Status updated"}

def _admin_complaint_out(c: Complaint, db: Session) -> dict:
    user = db.get(User, c.user_id)
    return {
        "id": c.id,
        "title": c.title,
        "description": c.description or "",
        "damageType": c.damage_type,
        "status": c.status,
        "submittedBy": user.email if user else c.user_email,
        "submittedAt": c.submitted_at,
        "latitude": c.latitude,
        "longitude": c.longitude,
        "hasPhoto": c.media_path is not None
    }


# ── Admin: Users ──────────────────────────────────────────────────────────────

@app.get("/admin/users", response_model=List[AdminUserOut])
def admin_list_users(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    users = db.query(User).all()
    return [_admin_user_out(u, db) for u in users]

@app.patch("/admin/users/{user_id}/warn", response_model=MessageOut)
def admin_warn_user(
    user_id: str,
    body: WarnUserIn,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, "User not found")
    user.warning_count = (user.warning_count or 0) + 1
    db.commit()
    return {"message": f"Warning issued to {user.email}"}

@app.patch("/admin/users/{user_id}/ban", response_model=MessageOut)
def admin_ban_user(
    user_id: str,
    body: BanUserIn,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, "User not found")
    user.is_banned = True
    user.ban_reason = body.reason
    if body.isPermanent or body.banUntilMs is None:
        user.ban_until = None   # permanent
    else:
        user.ban_until = body.banUntilMs
    db.commit()
    return {"message": f"{user.email} has been banned"}

@app.patch("/admin/users/{user_id}/unban", response_model=MessageOut)
def admin_unban_user(
    user_id: str,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, "User not found")
    user.is_banned = False
    user.ban_reason = None
    user.ban_until = None
    db.commit()
    return {"message": f"{user.email} has been unbanned"}

def _admin_user_out(u: User, db: Session) -> dict:
    report_count = db.query(Complaint).filter(Complaint.user_id == u.id).count()
    return {
        "id": u.id,
        "name": f"{u.first_name} {u.last_name}",
        "email": u.email,
        "role": u.role,
        "reportCount": report_count,
        "falseReportCount": u.false_report_count or 0,
        "warningCount": u.warning_count or 0,
        "isBanned": u.is_banned or False,
        "banReason": u.ban_reason,
        "banUntilMs": u.ban_until
    }


# ── Survey chunks ──────────────────────────────────────────────────────────────

@app.post("/surveys/chunks", response_model=ChunkOut, status_code=201)
async def upload_chunk(
    video: UploadFile = File(...),
    gps: UploadFile = File(None),
    course_id: str = Form(...),
    time_of_day: str = Form(...),
    recorded_at: int = Form(...),
    duration_seconds: float = Form(...),
    current: User = Depends(get_current_user)
):
    chunk_id = str(uuid.uuid4())
    dest_dir = os.path.join(SURVEYS_DIR, current.id, course_id)
    os.makedirs(dest_dir, exist_ok=True)

    # Save video file
    video_dest = os.path.join(dest_dir, f"{chunk_id}_{video.filename}")
    with open(video_dest, "wb") as f:
        shutil.copyfileobj(video.file, f)

    # Save GPS JSON if provided
    if gps and gps.filename:
        gps_dest = os.path.join(dest_dir, f"{chunk_id}_gps.json")
        with open(gps_dest, "wb") as f:
            shutil.copyfileobj(gps.file, f)

    return {"chunkId": chunk_id, "message": "Chunk received"}
