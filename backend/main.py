# main.py
import csv
import io
import json as _json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from math import radians, cos, sin, asin, sqrt
from pydantic import BaseModel


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Straight-line distance in metres between two GPS coordinates."""
    R = 6_371_000
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * R * asin(sqrt(min(a, 1.0)))


def _count_to_severity(count: int) -> str:
    if count >= 7: return "CRITICAL"
    if count >= 4: return "HIGH"
    if count >= 2: return "MEDIUM"
    return "LOW"

_SEVERITY_RANK = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}

def _build_event_points(db) -> list[tuple[float, float]]:
    """
    Collect all GPS-tagged event coordinates used for proximity severity computation.
    Includes every complaint with coordinates + every SurveyDamageInstance with coordinates.
    Pre-fetch once per request and pass into helpers to avoid repeated full-table scans.
    """
    points: list[tuple[float, float]] = []
    for c in db.query(Complaint).filter(
        Complaint.latitude.isnot(None), Complaint.longitude.isnot(None)
    ).all():
        points.append((float(c.latitude), float(c.longitude)))
    for inst in db.query(SurveyDamageInstance).filter(
        SurveyDamageInstance.lat.isnot(None), SurveyDamageInstance.lng.isnot(None)
    ).all():
        points.append((float(inst.lat), float(inst.lng)))
    return points

def _proximity_sev(lat: float, lng: float, event_points: list[tuple[float, float]]) -> str:
    """Proximity severity for a single GPS point against a pre-built event pool."""
    RADIUS_M = 2
    count = sum(1 for (elat, elng) in event_points
                if _haversine_m(lat, lng, elat, elng) <= RADIUS_M)
    return _count_to_severity(count)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import jwt, JWTError
from sqlalchemy.orm import Session

from auth import hash_password, verify_password, create_access_token
from database import Base, engine, get_db
from detection_tasks import schedule_complaint_detection, schedule_survey_detection
from ml_inference import is_model_loaded, load_model
from models import AccountDeletionRequest, Alert, Complaint, DetectionResult, Survey, SurveyDamageInstance, User
from schemas import (
    AccountDeletionRequestIn, AdminComplaintOut, AdminDeletionRequestOut,
    AdminSurveyOut, AdminUserOut, AnalyticsTimelinePoint, BanUserIn, ChunkOut,
    ComplaintDetailOut, ComplaintListItem, DamageBreakdownPoint, DamageTypeBreakdown,
    DetectionResultOut, MessageOut, MeOut, RegisterIn, RegisterOut, LoginIn, TokenOut,
    ReportGenerateIn, ReportGenerateOut, SeverityTrendPoint,
    SurveyDetailOut, SurveyIn, SurveyListItem, UpdateComplaintStatusIn,
    UpdateProfileIn, WarnUserIn,
)
from settings import settings
from storage import (
    COMPLAINT_BUCKET, DETECTION_BUCKET, SURVEY_BUCKET, SURVEY_GPS_BUCKET,
    delete_file, download_survey_gps, get_signed_url,
    list_analyzed_video_files, list_survey_files, list_survey_gps_files,
    upload_complaint_photo, upload_survey_gps, upload_survey_video,
)
from typing import List, Optional


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML model at startup in a thread (non-blocking)."""
    import asyncio
    logging.getLogger("startup").info("Loading AI model — this may take a few seconds...")
    await asyncio.get_event_loop().run_in_executor(None, load_model)
    status_msg = "✓ Model loaded and ready" if is_model_loaded() else "✗ Model failed to load — check model path"
    logging.getLogger("startup").info(status_msg)
    yield


app = FastAPI(title="Road Damage API", lifespan=lifespan)
Base.metadata.create_all(bind=engine)

# ── Schema migrations (idempotent — safe to run on every restart) ─────────────
# create_all() only creates new tables; it never alters existing ones.
# Use ADD COLUMN IF NOT EXISTS for any column added after initial deploy.
from sqlalchemy import text as _text, inspect as _inspect
with next(get_db()) as _db:
    _migrations = [
        # detection_results: columns added for GPS-tagged detection dots
        "ALTER TABLE detection_results ADD COLUMN IF NOT EXISTS all_detections_json TEXT",
        "ALTER TABLE detection_results ADD COLUMN IF NOT EXISTS severity VARCHAR",
        # users: ban/warn columns
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS is_banned BOOLEAN NOT NULL DEFAULT FALSE",
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS ban_reason VARCHAR",
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS ban_until BIGINT",
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS warning_count INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS false_report_count INTEGER NOT NULL DEFAULT 0",
        # surveys / complaints: GPS coordinates
        "ALTER TABLE surveys ADD COLUMN IF NOT EXISTS latitude FLOAT",
        "ALTER TABLE surveys ADD COLUMN IF NOT EXISTS longitude FLOAT",
        "ALTER TABLE complaints ADD COLUMN IF NOT EXISTS latitude FLOAT",
        "ALTER TABLE complaints ADD COLUMN IF NOT EXISTS longitude FLOAT",
        # survey_damage_instances table — created by SQLAlchemy Base.metadata.create_all,
        # but add any future columns here with IF NOT EXISTS as usual.
        # alerts table
        """CREATE TABLE IF NOT EXISTS alerts (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            title TEXT NOT NULL,
            message TEXT NOT NULL,
            source_type TEXT,
            source_id TEXT,
            is_read BOOLEAN NOT NULL DEFAULT FALSE,
            created_at TIMESTAMPTZ DEFAULT NOW()
        )""",
    ]
    for stmt in _migrations:
        try:
            _db.execute(_text(stmt))
        except Exception as _e:
            logging.getLogger("migration").warning("Migration skipped (%s): %s", stmt[:60], _e)
    _db.commit()

# ── One-time data migration: rename legacy "user" role to "citizen" ────────────
with next(get_db()) as _db:
    _db.execute(__import__("sqlalchemy").text("UPDATE users SET role = 'citizen' WHERE role = 'user'"))
    _db.commit()
bearer = HTTPBearer()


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
    if current.role not in ("admin", "super_admin"):
        raise HTTPException(status_code=403, detail="Admin access required")
    return current

def require_super_admin(current: User = Depends(get_current_user)) -> User:
    if current.role != "super_admin":
        raise HTTPException(status_code=403, detail="Super admin access required")
    return current


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/admin/ml-status")
def ml_status(admin: User = Depends(require_admin)):
    """Debug endpoint: check whether the detection model loaded successfully."""
    return {"loaded": is_model_loaded(), "model": "yolov11x"}


@app.post("/admin/migrate-damage-types")
def migrate_damage_types(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    """One-time migration: normalise old space-separated damage type names to underscore form."""
    from sqlalchemy import text as sa_text
    renames = [
        ("ALLIGATOR CRACK",    "ALLIGATOR_CRACK"),
        ("LONGITUDINAL CRACK", "LONGITUDINAL_CRACK"),
        ("TRANSVERSE CRACK",   "TRANSVERSE_CRACK"),
        ("MARKING DAMAGE",     "OTHER"),
    ]
    totals: dict[str, int] = {}
    for old, new in renames:
        r1 = db.execute(sa_text("UPDATE detection_results SET best_damage_type = :new WHERE best_damage_type = :old"), {"old": old, "new": new})
        r2 = db.execute(sa_text("UPDATE survey_damage_instances SET damage_type = :new WHERE damage_type = :old"), {"old": old, "new": new})
        totals[f"{old} → {new}"] = (r1.rowcount or 0) + (r2.rowcount or 0)
    db.commit()
    return {"migrated": totals}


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
    return {"id": current.id, "email": current.email, "name": f"{current.first_name} {current.last_name}", "role": current.role, "mobile": current.mobile}

@app.patch("/users/me", response_model=MeOut)
def update_me(body: UpdateProfileIn, current: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if body.first_name is not None:
        current.first_name = body.first_name
    if body.last_name is not None:
        current.last_name = body.last_name
    if body.mobile is not None:
        current.mobile = body.mobile
    db.commit()
    db.refresh(current)
    return {"id": current.id, "email": current.email, "name": f"{current.first_name} {current.last_name}", "role": current.role, "mobile": current.mobile}

@app.delete("/users/me", response_model=MessageOut)
def delete_my_account(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    """Admin self-deletion: wipes all data and the account immediately."""
    user_complaints = db.query(Complaint).filter(Complaint.user_id == admin.id).all()
    for c in user_complaints:
        if c.media_path:
            delete_file(COMPLAINT_BUCKET, c.media_path)
        db.delete(c)
    for s in db.query(Survey).filter(Survey.user_id == admin.id).all():
        db.query(SurveyDamageInstance).filter(SurveyDamageInstance.survey_id == s.id).delete()
        db.delete(s)
    db.delete(admin)
    db.commit()
    return {"message": "Account deleted successfully"}


# ── Complaints ────────────────────────────────────────────────────────────────

@app.post("/complaints", response_model=ComplaintDetailOut, status_code=201)
async def submit_complaint(
    background_tasks: BackgroundTasks,
    title: str = Form(...),
    description: str = Form(""),
    damage_type: str = Form(...),
    latitude: float = Form(None),
    longitude: float = Form(None),
    submitted_at: int = Form(None),
    photo: UploadFile = File(None),
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    media_path = None
    if photo and photo.filename:
        filename = f"{int(time.time()*1000)}_{photo.filename}"
        media_path = upload_complaint_photo(await photo.read(), filename)

    # If a photo was uploaded, go straight to IN_REVIEW so the model can process it.
    # Without a photo there's nothing to analyse — stay OPEN.
    initial_status = "IN_REVIEW" if media_path else "OPEN"

    complaint = Complaint(
        user_id=current.id,
        user_email=current.email,
        title=title,
        description=description,
        damage_type=damage_type,
        status=initial_status,
        latitude=latitude,
        longitude=longitude,
        media_path=media_path,
        submitted_at=submitted_at or int(time.time() * 1000)
    )
    db.add(complaint); db.commit(); db.refresh(complaint)

    if media_path:
        background_tasks.add_task(schedule_complaint_detection, complaint.id)

    return _complaint_detail_out(complaint, current.email, db)

@app.get("/complaints", response_model=List[ComplaintListItem])
def list_complaints(current: User = Depends(get_current_user), db: Session = Depends(get_db)):
    complaints = db.query(Complaint).filter(Complaint.user_id == current.id).all()
    return [{"id": c.id, "title": c.title, "description": c.description, "submitted_at": c.submitted_at} for c in complaints]

@app.get("/complaints/{complaint_id}", response_model=ComplaintDetailOut)
def get_complaint(complaint_id: str, current: User = Depends(get_current_user), db: Session = Depends(get_db)):
    complaint = db.get(Complaint, complaint_id)
    if not complaint:
        raise HTTPException(404, "Complaint not found")
    if current.role not in ("admin", "super_admin") and complaint.user_id != current.id:
        raise HTTPException(403, "Access denied")
    return _complaint_detail_out(complaint, complaint.user_email, db)

@app.patch("/complaints/{complaint_id}", response_model=ComplaintDetailOut)
async def update_complaint(
    complaint_id: str,
    title: str = Form(None),
    description: str = Form(None),
    damage_type: str = Form(None),
    photo: UploadFile = File(None),
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    complaint = db.get(Complaint, complaint_id)
    if not complaint:
        raise HTTPException(404, "Complaint not found")
    if complaint.user_id != current.id:
        raise HTTPException(403, "You can only edit your own complaints")
    if complaint.status not in ("PENDING", "OPEN"):
        raise HTTPException(403, "Only PENDING or OPEN complaints can be edited")
    if title is not None:
        complaint.title = title.strip()
    if description is not None:
        complaint.description = description.strip()
    if damage_type is not None:
        complaint.damage_type = damage_type
    if photo and photo.filename:
        if complaint.media_path:
            delete_file(COMPLAINT_BUCKET, complaint.media_path)
        filename = f"{int(time.time()*1000)}_{photo.filename}"
        complaint.media_path = upload_complaint_photo(await photo.read(), filename)
    db.commit(); db.refresh(complaint)
    return _complaint_detail_out(complaint, complaint.user_email, db)

@app.delete("/complaints/{complaint_id}", response_model=MessageOut)
def delete_complaint(complaint_id: str, current: User = Depends(get_current_user), db: Session = Depends(get_db)):
    complaint = db.get(Complaint, complaint_id)
    if not complaint:
        raise HTTPException(404, "Complaint not found")
    if complaint.user_id != current.id:
        raise HTTPException(403, "You can only delete your own complaints")
    if complaint.media_path:
        delete_file(COMPLAINT_BUCKET, complaint.media_path)
    for det in db.query(DetectionResult).filter(
        DetectionResult.source_type == "COMPLAINT", DetectionResult.source_id == complaint_id
    ).all():
        if det.annotated_image_path:
            try:
                delete_file(DETECTION_BUCKET, det.annotated_image_path)
            except Exception:
                pass
        db.delete(det)
    db.query(Alert).filter(Alert.source_type == "COMPLAINT", Alert.source_id == complaint_id).delete()
    db.delete(complaint)
    db.commit()
    return {"message": "Complaint deleted successfully"}

def _get_detection_out(
    db: Session,
    source_type: str,
    source_id: str,
    event_points: list[tuple[float, float]] | None = None,
) -> DetectionResultOut | None:
    """Fetch the latest detection result for a complaint or survey."""
    r = (
        db.query(DetectionResult)
        .filter(DetectionResult.source_type == source_type, DetectionResult.source_id == source_id)
        .order_by(DetectionResult.detected_at.desc())
        .first()
    )
    if not r:
        return None
    annotated_url = None
    if r.annotated_image_path:
        try:
            annotated_url = get_signed_url(DETECTION_BUCKET, r.annotated_image_path, expires_in=3600)
        except Exception:
            annotated_url = None

    all_dets = _json.loads(r.all_detections_json) if r.all_detections_json else []
    damage_breakdown = None
    avg_confidence   = None

    # Lazily build event_points if not passed in (only scans DB once per detail call)
    pts = event_points if event_points is not None else _build_event_points(db)

    # For surveys: build the breakdown from deduplicated SurveyDamageInstance rows
    # so the counts reflect unique physical damages, not raw per-frame hits.
    # For complaints: raw detections are fine (single image, no cross-frame dedup needed).
    proximity_severity = None
    if source_type == "SURVEY":
        instances = (
            db.query(SurveyDamageInstance)
            .filter(SurveyDamageInstance.survey_id == source_id)
            .all()
        )
        if instances:
            # Group instances by damage type; compute per-type proximity severity (max across instances)
            by_type: dict[str, list] = {}
            for inst in instances:
                by_type.setdefault(inst.damage_type, []).append(inst)
            damage_breakdown = []
            for dt, insts in sorted(by_type.items(), key=lambda x: -len(x[1])):
                confs = [i.best_confidence for i in insts]
                # Max proximity severity across GPS-tagged instances of this damage type
                type_prox = None
                for inst in insts:
                    if inst.lat is not None and inst.lng is not None:
                        ps = _proximity_sev(float(inst.lat), float(inst.lng), pts)
                        if type_prox is None or _SEVERITY_RANK[ps] > _SEVERITY_RANK[type_prox]:
                            type_prox = ps
                damage_breakdown.append(DamageTypeBreakdown(
                    damage_type=dt,
                    count=len(confs),
                    avg_confidence=round(sum(confs) / len(confs), 4),
                    proximity_severity=type_prox,
                ))
            all_confs = [i.best_confidence for i in instances]
            avg_confidence = round(sum(all_confs) / len(all_confs), 4)
    elif all_dets:
        by_type_raw: dict[str, list[float]] = {}
        for d in all_dets:
            dt   = d.get("damage_type") or d.get("class_name", "UNKNOWN")
            conf = float(d.get("confidence", 0.0))
            by_type_raw.setdefault(dt, []).append(conf)
        damage_breakdown = [
            DamageTypeBreakdown(
                damage_type=dt,
                count=len(confs),
                avg_confidence=round(sum(confs) / len(confs), 4),
            )
            for dt, confs in sorted(by_type_raw.items(), key=lambda x: -len(x[1]))
        ]
        all_confs    = [float(d.get("confidence", 0.0)) for d in all_dets]
        avg_confidence = round(sum(all_confs) / len(all_confs), 4)

    # Complaint proximity severity: based on GPS of the complaint itself
    if source_type == "COMPLAINT":
        c = db.get(Complaint, source_id)
        if c and c.latitude is not None and c.longitude is not None:
            proximity_severity = _proximity_sev(float(c.latitude), float(c.longitude), pts)

    return DetectionResultOut(
        detected=r.detected,
        detection_count=r.detection_count,
        avg_confidence=avg_confidence,
        damage_breakdown=damage_breakdown,
        best_confidence=r.best_confidence,
        best_damage_type=r.best_damage_type,
        severity=r.severity,
        proximity_severity=proximity_severity,
        bbox=[r.bbox_x1, r.bbox_y1, r.bbox_x2, r.bbox_y2] if r.bbox_x1 is not None else None,
        annotated_image_url=annotated_url,
        all_detections=all_dets or None,
        frames_processed=r.frames_processed,
        processing_time_ms=r.processing_time_ms,
        detected_at=int(r.detected_at.timestamp() * 1000) if r.detected_at else None,
    )


def _complaint_detail_out(c: Complaint, submitted_by: str, db: Session) -> dict:
    media_url = None
    if c.media_path:
        try:
            media_url = get_signed_url(COMPLAINT_BUCKET, c.media_path, expires_in=3600)
        except Exception:
            media_url = None
    return {
        "id": c.id,
        "title": c.title,
        "description": c.description,
        "damage_type": c.damage_type,
        "status": c.status,
        "latitude": c.latitude,
        "longitude": c.longitude,
        "submitted_at": c.submitted_at,
        "submitted_by": submitted_by,
        "media_url": media_url,
        "detection": _get_detection_out(db, "COMPLAINT", c.id),
    }


# ── Admin: Complaints ─────────────────────────────────────────────────────────

@app.get("/admin/complaints", response_model=List[AdminComplaintOut])
def admin_list_complaints(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    pts = _build_event_points(db)
    complaints = db.query(Complaint).all()
    return [_admin_complaint_out(c, db, pts) for c in complaints]

@app.post("/admin/complaints/{complaint_id}/run-detection", response_model=MessageOut)
def admin_run_complaint_detection(
    complaint_id: str,
    background_tasks: BackgroundTasks,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """Manually trigger AI detection on an existing complaint (for backfilling)."""
    complaint = db.get(Complaint, complaint_id)
    if not complaint:
        raise HTTPException(404, "Complaint not found")
    if not complaint.media_path:
        raise HTTPException(400, "Complaint has no photo to analyse")
    complaint.status = "IN_REVIEW"
    db.commit()
    background_tasks.add_task(schedule_complaint_detection, complaint_id)
    return {"message": "Detection queued"}


async def _groq_alert_message(system_prompt: str, user_prompt: str, fallback: str) -> str:
    try:
        async with httpx.AsyncClient(verify=False, timeout=15.0) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}", "Content-Type": "application/json"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user",   "content": user_prompt},
                    ],
                    "max_tokens": 200,
                    "temperature": 0.4,
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return fallback


_ALERT_SYSTEM = (
    "You are a government road infrastructure notification system for Haryana State (HARSAC). "
    "Write a concise in-app notification message (1-2 sentences, no greetings, no sign-offs)."
)


@app.patch("/admin/complaints/{complaint_id}/status", response_model=MessageOut)
async def admin_update_complaint_status(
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

    if body.status in ("APPROVED", "REJECTED"):
        det = (
            db.query(DetectionResult)
            .filter(DetectionResult.source_type == "COMPLAINT", DetectionResult.source_id == complaint_id)
            .order_by(DetectionResult.detected_at.desc())
            .first()
        )
        reported = complaint.damage_type or "unspecified damage"

        if body.status == "APPROVED":
            if det and det.detected:
                ai_ctx = f"AI confirmed {det.best_damage_type} at {int((det.best_confidence or 0)*100)}% confidence"
            else:
                ai_ctx = "accepted after manual review"
            msg = await _groq_alert_message(
                system_prompt=_ALERT_SYSTEM + " Max 60 words.",
                user_prompt=(
                    f'Complaint "{complaint.title}" reporting {reported} was APPROVED. '
                    f"{ai_ctx}. Confirm acceptance and that road repair will be scheduled."
                ),
                fallback=f'Your complaint "{complaint.title}" has been approved. Our team will schedule the necessary road repairs.',
            )
            alert_title = "Complaint Approved"
        else:
            if det and det.detected and det.best_damage_type and det.best_damage_type.upper() != (complaint.damage_type or "").upper():
                ai_ctx = f"AI detected {det.best_damage_type} ({int((det.best_confidence or 0)*100)}% confidence) instead of the reported {reported}"
            elif det and not det.detected:
                ai_ctx = "AI found no road damage in the submitted image"
            else:
                ai_ctx = f"AI analysis confidence was insufficient to validate the reported {reported}"
            msg = await _groq_alert_message(
                system_prompt=_ALERT_SYSTEM + " Max 80 words. Be specific about any damage-type mismatch.",
                user_prompt=(
                    f'Complaint "{complaint.title}" reporting {reported} was REJECTED. '
                    f"AI result: {ai_ctx}. Explain precisely why it was rejected."
                ),
                fallback=f'Your complaint "{complaint.title}" was rejected. {ai_ctx.capitalize()}.',
            )
            alert_title = "Complaint Rejected"

        db.add(Alert(
            user_id=complaint.user_id,
            title=alert_title,
            message=msg,
            source_type="COMPLAINT",
            source_id=complaint_id,
        ))

    db.commit()
    return {"message": "Status updated"}

def _admin_complaint_out(c: Complaint, db: Session, event_points=None) -> dict:
    user = db.get(User, c.user_id)
    media_url = None
    if c.media_path:
        try:
            media_url = get_signed_url(COMPLAINT_BUCKET, c.media_path, expires_in=3600)
        except Exception:
            media_url = None
    return {
        "id": c.id,
        "title": c.title,
        "description": c.description or "",
        "damage_type": c.damage_type,
        "status": c.status,
        "submitted_by": user.email if user else c.user_email,
        "submitted_at": c.submitted_at,
        "latitude": c.latitude,
        "longitude": c.longitude,
        "has_photo": c.media_path is not None,
        "media_url": media_url,
        "detection": _get_detection_out(db, "COMPLAINT", c.id, event_points),
    }


# ── Admin: Users ──────────────────────────────────────────────────────────────

@app.get("/admin/surveys", response_model=List[AdminSurveyOut])
def admin_list_surveys(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    pts = _build_event_points(db)
    surveys = db.query(Survey).all()
    return [{
        "id": s.id,
        "title": s.title,
        "description": s.description,
        "submitted_by": s.user_email,
        "submitted_at": s.submitted_at,
        "status": s.status,
        "has_video": s.course_id is not None,
        "detection": _get_detection_out(db, "SURVEY", s.id, pts),
    } for s in surveys]

@app.patch("/admin/surveys/{survey_id}/status", response_model=MessageOut)
async def admin_update_survey_status(
    survey_id: str,
    body: UpdateComplaintStatusIn,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    survey = db.get(Survey, survey_id)
    if not survey:
        raise HTTPException(404, "Survey not found")
    survey.status = body.status

    if body.status in ("APPROVED", "REJECTED"):
        det = (
            db.query(DetectionResult)
            .filter(DetectionResult.source_type == "SURVEY", DetectionResult.source_id == survey_id)
            .order_by(DetectionResult.detected_at.desc())
            .first()
        )

        if body.status == "APPROVED":
            if det and det.detected:
                ai_ctx = f"AI found {det.detection_count} damage instance(s) including {det.best_damage_type}"
            else:
                ai_ctx = "accepted after manual review"
            msg = await _groq_alert_message(
                system_prompt=_ALERT_SYSTEM + " Max 60 words.",
                user_prompt=(
                    f'Road survey "{survey.title}" was APPROVED. '
                    f"{ai_ctx}. Confirm acceptance and that findings will be actioned."
                ),
                fallback=f'Your road survey "{survey.title}" has been approved. The findings will be reviewed for action.',
            )
            alert_title = "Survey Approved"
        else:
            if det and not det.detected:
                ai_ctx = "AI found no road damage across the submitted video frames"
            elif det and det.detected:
                ai_ctx = f"AI detected {det.best_damage_type} but the submission did not meet acceptance criteria"
            else:
                ai_ctx = "the submission could not be validated"
            msg = await _groq_alert_message(
                system_prompt=_ALERT_SYSTEM + " Max 80 words.",
                user_prompt=(
                    f'Road survey "{survey.title}" was REJECTED. '
                    f"AI result: {ai_ctx}. Explain why it was rejected."
                ),
                fallback=f'Your road survey "{survey.title}" was rejected. {ai_ctx.capitalize()}.',
            )
            alert_title = "Survey Rejected"

        db.add(Alert(
            user_id=survey.user_id,
            title=alert_title,
            message=msg,
            source_type="SURVEY",
            source_id=survey_id,
        ))

    db.commit()
    return {"message": "Survey status updated"}


class AdminWarnIn(BaseModel):
    source_type: str   # "COMPLAINT" | "SURVEY"
    source_id: str
    message: str


class WarnPreviewIn(BaseModel):
    source_type: str
    source_id: str


@app.post("/admin/alerts/warn/preview", response_model=MessageOut)
async def admin_preview_warn_message(
    body: WarnPreviewIn,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    if body.source_type == "COMPLAINT":
        source = db.get(Complaint, body.source_id)
        if not source:
            raise HTTPException(404, "Complaint not found")
        reported = source.damage_type or "road damage"
        det = (
            db.query(DetectionResult)
            .filter(DetectionResult.source_type == "COMPLAINT", DetectionResult.source_id == body.source_id)
            .order_by(DetectionResult.detected_at.desc()).first()
        )
        sub_ctx = f'complaint titled "{source.title}" reporting {reported}'
        if det and det.detected:
            ai_note = f'AI detected {det.best_damage_type} at {int((det.best_confidence or 0)*100)}% confidence'
            if det.best_damage_type and det.best_damage_type.upper() != reported.upper():
                ai_note += f', which differs from the reported {reported}'
            sub_ctx += f'. {ai_note}'
        elif det and not det.detected:
            sub_ctx += '. AI analysis found no road damage in the submitted image'
    else:
        source = db.get(Survey, body.source_id)
        if not source:
            raise HTTPException(404, "Survey not found")
        det = (
            db.query(DetectionResult)
            .filter(DetectionResult.source_type == "SURVEY", DetectionResult.source_id == body.source_id)
            .order_by(DetectionResult.detected_at.desc()).first()
        )
        sub_ctx = f'road survey titled "{source.title}"'
        if det and det.detected:
            sub_ctx += f'. AI detected {det.detection_count} damage instance(s) including {det.best_damage_type}'
        elif det and not det.detected:
            sub_ctx += '. AI analysis found no road damage in the submitted footage'

    msg = await _groq_alert_message(
        system_prompt=(
            "You are a senior government road infrastructure officer for Haryana State (HARSAC). "
            "Write a formal, official 2-3 sentence warning notification for a citizen. "
            "Be precise about the issue. Professional tone. No greetings, no sign-offs. Max 90 words."
        ),
        user_prompt=(
            f"Issue an official warning about the citizen's {sub_ctx}. "
            "State clearly what the problem is and what the citizen must ensure in future submissions."
        ),
        fallback=f'Your submission "{source.title}" has been flagged for review. Please ensure your future submissions are accurate and meet the required standards. Repeated violations may result in further action.',
    )
    return {"message": msg}


@app.post("/admin/alerts/warn", response_model=MessageOut)
def admin_issue_warn(
    body: AdminWarnIn,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    if body.source_type == "COMPLAINT":
        source = db.get(Complaint, body.source_id)
    elif body.source_type == "SURVEY":
        source = db.get(Survey, body.source_id)
    else:
        raise HTTPException(400, "source_type must be COMPLAINT or SURVEY")
    if not source:
        raise HTTPException(404, "Submission not found")
    user = db.get(User, source.user_id)
    if user:
        user.warning_count = (user.warning_count or 0) + 1
    db.add(Alert(
        user_id=source.user_id,
        title=f"Warning regarding: {source.title}",
        message=body.message,
        source_type=body.source_type,
        source_id=body.source_id,
    ))
    db.commit()
    return {"message": "Warning sent"}

@app.get("/admin/surveys/{survey_id}/gps-track")
def admin_get_survey_gps_track(
    survey_id: str,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    survey = db.get(Survey, survey_id)
    if not survey:
        raise HTTPException(404, "Survey not found")
    points = download_survey_gps(survey.user_id, survey_id)
    return {
        "survey_id": survey_id,
        "title": survey.title,
        "points": [{"lat": p["lat"], "lng": p["lng"]} for p in points if "lat" in p and "lng" in p]
    }

@app.get("/admin/detections")
def admin_get_all_detections(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    """
    Return ALL GPS-tagged damage detections from every survey, with proximity-based severity.
    Reads from SurveyDamageInstance (one row per unique physical damage) so each dot on the
    map corresponds to exactly one real damage — no per-frame duplicates.
    Severity = count of any damage event (survey instances + complaints) within 2 m radius.
    """
    RADIUS_M = 2

    # ── Build the pool of all GPS event points used for proximity counting ───
    all_event_points: list[tuple[float, float]] = []

    # Complaints with GPS coordinates
    for c in db.query(Complaint).filter(
        Complaint.latitude.isnot(None), Complaint.longitude.isnot(None)
    ).all():
        all_event_points.append((float(c.latitude), float(c.longitude)))

    # Unique damage instances that have GPS coordinates
    gps_instances = (
        db.query(SurveyDamageInstance)
        .filter(
            SurveyDamageInstance.lat.isnot(None),
            SurveyDamageInstance.lng.isnot(None),
        )
        .all()
    )
    for inst in gps_instances:
        all_event_points.append((float(inst.lat), float(inst.lng)))

    # ── Build survey title lookup ─────────────────────────────────────────────
    survey_ids = {inst.survey_id for inst in gps_instances}
    survey_titles: dict[str, str] = {}
    for sid in survey_ids:
        s = db.get(Survey, sid)
        if s:
            survey_titles[sid] = s.title

    # ── For each unique damage instance compute proximity-based severity ──────
    result = []
    for inst in gps_instances:
        lat, lng = float(inst.lat), float(inst.lng)
        nearby = sum(
            1 for (elat, elng) in all_event_points
            if _haversine_m(lat, lng, elat, elng) <= RADIUS_M
        )
        result.append({
            "damage_type":  inst.damage_type,
            "severity":     inst.severity or _count_to_severity(nearby),
            "event_count":  nearby,
            "confidence":   float(inst.best_confidence),
            "latitude":     lat,
            "longitude":    lng,
            "survey_id":    inst.survey_id,
            "survey_title": survey_titles.get(inst.survey_id, ""),
        })

    return {"detections": result}


@app.post("/admin/surveys/{survey_id}/run-detection", response_model=MessageOut)
def admin_run_survey_detection(
    survey_id: str,
    background_tasks: BackgroundTasks,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """
    Re-trigger AI detection for a survey whose videos are already on the server.
    Use this for surveys processed before the GPS-tagging fix — no re-upload needed.
    Deletes the old DetectionResult so a fresh GPS-tagged one is stored.
    """
    survey = db.get(Survey, survey_id)
    if not survey:
        raise HTTPException(404, "Survey not found")
    if not survey.course_id:
        raise HTTPException(400, "No video chunks uploaded yet — nothing to analyse")
    for old in db.query(DetectionResult).filter(
        DetectionResult.source_type == "SURVEY", DetectionResult.source_id == survey_id
    ).all():
        db.delete(old)
    db.query(SurveyDamageInstance).filter(SurveyDamageInstance.survey_id == survey_id).delete()
    survey.status = "IN_REVIEW"
    db.commit()
    background_tasks.add_task(schedule_survey_detection, survey_id)
    return {"message": "Detection re-queued"}


@app.get("/admin/surveys/{survey_id}/gps-debug")
def admin_gps_debug(survey_id: str, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    """
    Diagnostic: show what GPS files exist for a survey and how many points each has.
    Also shows whether stored detections have GPS coordinates.
    """
    import storage as _storage_mod
    survey = db.get(Survey, survey_id)
    if not survey:
        raise HTTPException(404, "Survey not found")

    # List GPS files and sample each one
    gps_files_info = []
    try:
        gps_paths = list_survey_gps_files(survey.user_id, survey_id)
        if not gps_paths:
            gps_files_info = [{"note": "No GPS files found in bucket for this survey"}]
        for path in gps_paths:
            try:
                data = _storage_mod._client.storage.from_(SURVEY_GPS_BUCKET).download(path)
                pts  = _json.loads(data)
                gps_files_info.append({
                    "path":        path,
                    "point_count": len(pts),
                    "first_ts":    pts[0].get("timestamp") if pts else None,
                    "last_ts":     pts[-1].get("timestamp") if pts else None,
                    "sample_pt":   pts[0] if pts else None,
                })
            except Exception as e:
                gps_files_info.append({"path": path, "error": str(e)})
    except Exception as e:
        gps_files_info = [{"error": f"Bucket listing failed: {e}"}]

    # Show latest stored detection result
    det = (
        db.query(DetectionResult)
        .filter(DetectionResult.source_type == "SURVEY", DetectionResult.source_id == survey_id)
        .order_by(DetectionResult.detected_at.desc())
        .first()
    )
    det_summary = None
    if det and det.all_detections_json:
        dets         = _json.loads(det.all_detections_json)
        with_gps     = sum(1 for d in dets if d.get("lat") is not None)
        without_gps  = len(dets) - with_gps
        det_summary  = {
            "total":       len(dets),
            "with_gps":    with_gps,
            "without_gps": without_gps,
            "sample":      dets[:3],
        }
    elif det:
        det_summary = {"note": "DetectionResult row exists but all_detections_json is null/empty"}
    else:
        det_summary = {"note": "No DetectionResult row found for this survey"}

    return {
        "survey_id":    survey_id,
        "survey_title": survey.title,
        "status":       survey.status,
        "gps_files":    gps_files_info,
        "detections":   det_summary,
    }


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
    db.add(Alert(
        user_id=user_id,
        title="Official Warning",
        message=body.reason,
        source_type=None,
        source_id=None,
    ))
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
    if body.is_permanent or body.ban_until_ms is None:
        user.ban_until = None
        ban_detail = "Your account has been permanently banned."
    else:
        user.ban_until = body.ban_until_ms
        until_str = datetime.fromtimestamp(body.ban_until_ms / 1000, tz=timezone.utc).strftime("%d %b %Y")
        ban_detail = f"Your account has been banned until {until_str}."
    db.add(Alert(
        user_id=user_id,
        title="Account Banned",
        message=f"{ban_detail} Reason: {body.reason}",
        source_type=None,
        source_id=None,
    ))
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

@app.patch("/admin/users/{user_id}/make-admin", response_model=MessageOut)
def admin_make_admin(
    user_id: str,
    admin: User = Depends(require_super_admin),
    db: Session = Depends(get_db)
):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, "User not found")
    if user.role != "citizen":
        raise HTTPException(400, "User is not a citizen")
    user.role = "admin"
    db.commit()
    return {"message": f"{user.email} has been promoted to admin"}

@app.patch("/admin/users/{user_id}/remove-admin", response_model=MessageOut)
def admin_remove_admin(
    user_id: str,
    admin: User = Depends(require_super_admin),
    db: Session = Depends(get_db)
):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, "User not found")
    if user.role not in ("admin", "super_admin"):
        raise HTTPException(400, "User is not an admin")
    if user.id == admin.id:
        raise HTTPException(400, "Cannot remove your own admin role")
    user.role = "citizen"
    db.commit()
    return {"message": f"{user.email} has been demoted to citizen"}

def _admin_user_out(u: User, db: Session) -> dict:
    report_count = db.query(Complaint).filter(Complaint.user_id == u.id).count()
    return {
        "id": u.id,
        "name": f"{u.first_name} {u.last_name}",
        "email": u.email,
        "role": u.role,
        "report_count": report_count,
        "false_report_count": u.false_report_count or 0,
        "warning_count": u.warning_count or 0,
        "is_banned": u.is_banned or False,
        "ban_reason": u.ban_reason,
        "ban_until_ms": u.ban_until
    }


# ── Surveys ───────────────────────────────────────────────────────────────────

@app.post("/surveys", response_model=SurveyListItem, status_code=201)
def create_survey(
    body: SurveyIn,
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    if db.query(Survey).filter(Survey.title == body.title).first():
        raise HTTPException(400, "A survey with this title already exists. Please use a unique title.")
    survey = Survey(
        user_id=current.id,
        user_email=current.email,
        title=body.title,
        description=body.description,
        time_of_day=body.time_of_day,
        latitude=body.latitude,
        longitude=body.longitude,
        submitted_at=int(time.time() * 1000),
    )
    db.add(survey); db.commit(); db.refresh(survey)
    return {"id": survey.id, "title": survey.title, "description": survey.description, "submitted_at": survey.submitted_at}

@app.get("/surveys", response_model=List[SurveyListItem])
def list_surveys(current: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if current.role in ("admin", "super_admin"):
        surveys = db.query(Survey).all()
    else:
        surveys = db.query(Survey).filter(Survey.user_id == current.id).all()
    return [{"id": s.id, "title": s.title, "description": s.description, "submitted_at": s.submitted_at} for s in surveys]

@app.get("/surveys/{survey_id}/gps-track")
def get_survey_gps_track(
    survey_id: str,
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    survey = db.get(Survey, survey_id)
    if not survey:
        raise HTTPException(404, "Survey not found")
    if current.role not in ("admin", "super_admin") and survey.user_id != current.id:
        raise HTTPException(403, "Not authorized")
    points = download_survey_gps(survey.user_id, survey_id)
    return {
        "survey_id": survey_id,
        "title": survey.title,
        "points": [{"lat": p["lat"], "lng": p["lng"]} for p in points if "lat" in p and "lng" in p]
    }

@app.delete("/surveys/{survey_id}", response_model=MessageOut)
def delete_survey(survey_id: str, current: User = Depends(get_current_user), db: Session = Depends(get_db)):
    survey = db.get(Survey, survey_id)
    if not survey:
        raise HTTPException(404, "Survey not found")
    if survey.user_id != current.id:
        raise HTTPException(403, "You can only delete your own surveys")
    # Delete all storage files (best-effort, log failures)
    for path in list_survey_files(current.id, survey_id):
        try:
            delete_file(SURVEY_BUCKET, path)
        except Exception as e:
            logger.warning("Could not delete video %s: %s", path, e)
    for path in list_survey_gps_files(current.id, survey_id):
        try:
            delete_file(SURVEY_GPS_BUCKET, path)
        except Exception as e:
            logger.warning("Could not delete GPS file %s: %s", path, e)
    # Delete all detection results for this survey (re-runs can leave multiple rows)
    for det in db.query(DetectionResult).filter(
        DetectionResult.source_type == "SURVEY", DetectionResult.source_id == survey_id
    ).all():
        if det.annotated_image_path:
            try:
                delete_file(DETECTION_BUCKET, det.annotated_image_path)
            except Exception:
                pass
        db.delete(det)
    # Delete deduplicated damage instances
    db.query(SurveyDamageInstance).filter(SurveyDamageInstance.survey_id == survey_id).delete()
    db.query(Alert).filter(Alert.source_type == "SURVEY", Alert.source_id == survey_id).delete()
    # Delete annotated videos uploaded by the AI pipeline (surveys/{survey_id}/annotated_*.mp4)
    try:
        for path in list_analyzed_video_files(survey_id):
            try:
                delete_file(DETECTION_BUCKET, path)
            except Exception as e:
                logger.warning("Could not delete analyzed video %s: %s", path, e)
    except Exception as e:
        logger.warning("Could not list analyzed videos for survey %s: %s", survey_id, e)
    db.delete(survey)
    db.commit()
    return {"message": "Survey deleted successfully"}

@app.get("/surveys/{survey_id}", response_model=SurveyDetailOut)
def get_survey(survey_id: str, current: User = Depends(get_current_user), db: Session = Depends(get_db)):
    survey = db.get(Survey, survey_id)
    if not survey:
        raise HTTPException(404, "Survey not found")
    if current.role not in ("admin", "super_admin") and survey.user_id != current.id:
        raise HTTPException(403, "Access denied")
    return {
        "id": survey.id,
        "title": survey.title,
        "description": survey.description,
        "course_id": survey.course_id,
        "time_of_day": survey.time_of_day,
        "status": survey.status,
        "latitude": survey.latitude,
        "longitude": survey.longitude,
        "submitted_at": survey.submitted_at,
    }

@app.get("/surveys/{survey_id}/video-urls")
def get_survey_video_urls(
    survey_id: str,
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Return signed Supabase URLs for all uploaded video chunks of a survey."""
    survey = db.get(Survey, survey_id)
    if not survey:
        raise HTTPException(404, "Survey not found")
    if current.role not in ("admin", "super_admin") and survey.user_id != current.id:
        raise HTTPException(403, "Access denied")
    paths = list_survey_files(survey.user_id, survey_id)
    urls = [get_signed_url(SURVEY_BUCKET, p) for p in paths]
    return {"urls": urls}

@app.get("/surveys/{survey_id}/analyzed-video-urls")
def get_survey_analyzed_video_urls(
    survey_id: str,
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Return signed URLs for the AI-annotated video outputs for each chunk of a survey."""
    survey = db.get(Survey, survey_id)
    if not survey:
        raise HTTPException(404, "Survey not found")
    if current.role not in ("admin", "super_admin") and survey.user_id != current.id:
        raise HTTPException(403, "Access denied")
    try:
        paths = list_analyzed_video_files(survey_id)
    except RuntimeError as exc:
        logging.getLogger(__name__).error("analyzed-video-urls listing failed: %s", exc)
        raise HTTPException(500, f"Storage listing failed: {exc}")
    urls = []
    for p in paths:
        try:
            urls.append(get_signed_url(DETECTION_BUCKET, p))
        except Exception as exc:
            logging.getLogger(__name__).warning("Could not sign URL for %s: %s", p, exc)
    return {"urls": urls}


@app.get("/surveys/{survey_id}/detections")
def get_survey_detections(
    survey_id: str,
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Return deduplicated damage instances for a completed survey.
    Each item represents one unique physical damage (not one frame-level detection).
    Reads from survey_damage_instances; falls back to all_detections_json for
    surveys processed before the tracker was introduced.
    """
    survey = db.get(Survey, survey_id)
    if not survey:
        raise HTTPException(404, "Survey not found")
    if current.role not in ("admin", "super_admin") and survey.user_id != current.id:
        raise HTTPException(403, "Access denied")

    # ── Primary: read from the deduplicated instances table ─────────────────
    instances = (
        db.query(SurveyDamageInstance)
        .filter(SurveyDamageInstance.survey_id == survey_id)
        .order_by(SurveyDamageInstance.detected_at)
        .all()
    )
    if instances:
        result = []
        for inst in instances:
            if inst.lat is None or inst.lng is None:
                continue
            result.append({
                "instance_id":     inst.id,
                "damage_type":     inst.damage_type,
                "severity":        inst.severity,
                "confidence":      inst.best_confidence,
                "latitude":        inst.lat,
                "longitude":       inst.lng,
                "frame_count":     inst.frame_count,
                "server_chunk_id": inst.chunk_id,
                "frame_idx":       inst.first_seen_frame,
            })
        return {"survey_id": survey_id, "detections": result}

    # ── Fallback: old surveys without instance rows (parse raw JSON) ─────────
    det = (
        db.query(DetectionResult)
        .filter(DetectionResult.source_type == "SURVEY", DetectionResult.source_id == survey_id)
        .order_by(DetectionResult.detected_at.desc())
        .first()
    )
    if not det or not det.all_detections_json:
        return {"survey_id": survey_id, "detections": []}

    seen_instances: set[str] = set()
    result = []
    for d in _json.loads(det.all_detections_json):
        lat = d.get("lat")
        lng = d.get("lng")
        if lat is None or lng is None:
            continue
        # Deduplicate by instance_id if present (backfilled from tagged JSON)
        iid = d.get("instance_id")
        if iid:
            if iid in seen_instances:
                continue
            seen_instances.add(iid)
        result.append({
            "instance_id":     iid,
            "damage_type":     d.get("damage_type") or d.get("class_name", "UNKNOWN"),
            "severity":        d.get("severity"),
            "confidence":      float(d.get("confidence", 0.0)),
            "latitude":        float(lat),
            "longitude":       float(lng),
            "frame_count":     None,
            "server_chunk_id": d.get("server_chunk_id"),
            "frame_idx":       d.get("frame_idx", 0),
        })
    return {"survey_id": survey_id, "detections": result}


@app.post("/surveys/{survey_id}/chunks", response_model=ChunkOut, status_code=201)
async def upload_chunk(
    survey_id: str,
    video: UploadFile = File(...),
    gps: UploadFile = File(None),
    time_of_day: str = Form(...),
    recorded_at: int = Form(...),
    duration_seconds: float = Form(...),
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    survey = db.get(Survey, survey_id)
    if not survey:
        raise HTTPException(404, "Survey not found")
    if survey.user_id != current.id:
        raise HTTPException(403, "Access denied")

    chunk_id = str(uuid.uuid4())
    upload_survey_video(await video.read(), f"{chunk_id}_{video.filename}", current.id, survey_id)
    if gps and gps.filename:
        upload_survey_gps(await gps.read(), f"{chunk_id}_gps.json", current.id, survey_id)

    survey.course_id = survey_id
    survey.time_of_day = time_of_day
    survey.recorded_at = recorded_at
    survey.duration_seconds = (survey.duration_seconds or 0) + duration_seconds
    db.commit()

    return {"chunk_id": chunk_id, "message": "Chunk received"}

@app.post("/surveys/{survey_id}/finalize", response_model=MessageOut)
def finalize_survey(
    survey_id: str,
    background_tasks: BackgroundTasks,
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Called by the app after all video chunks have been uploaded.
    Sets status to IN_REVIEW and queues AI damage detection.
    """
    survey = db.get(Survey, survey_id)
    if not survey:
        raise HTTPException(404, "Survey not found")
    if current.role not in ("admin", "super_admin") and survey.user_id != current.id:
        raise HTTPException(403, "Access denied")
    if survey.status != "OPEN":
        raise HTTPException(400, "Survey has already been submitted for analysis")
    if not survey.course_id:
        raise HTTPException(400, "No video chunks uploaded yet — nothing to analyse")
    survey.status = "IN_REVIEW"
    db.commit()
    background_tasks.add_task(schedule_survey_detection, survey.id)
    return {"message": "Survey submitted for AI analysis"}


# Keep the old /surveys/chunks endpoint working for backward compatibility
@app.post("/surveys/chunks", response_model=ChunkOut, status_code=201)
async def upload_chunk_legacy(
    video: UploadFile = File(...),
    gps: UploadFile = File(None),
    course_id: str = Form(...),
    time_of_day: str = Form(...),
    recorded_at: int = Form(...),
    duration_seconds: float = Form(...),
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    chunk_id = str(uuid.uuid4())
    upload_survey_video(await video.read(), f"{chunk_id}_{video.filename}", current.id, course_id)
    if gps and gps.filename:
        upload_survey_video(await gps.read(), f"{chunk_id}_gps.json", current.id, course_id)
    return {"chunk_id": chunk_id, "message": "Chunk received"}


# ── Account deletion requests ─────────────────────────────────────────────────

@app.post("/account/delete-request", response_model=MessageOut, status_code=201)
def request_account_deletion(
    body: AccountDeletionRequestIn,
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    existing = db.query(AccountDeletionRequest).filter(
        AccountDeletionRequest.user_id == current.id,
        AccountDeletionRequest.status == "PENDING"
    ).first()
    if existing:
        raise HTTPException(400, "You already have a pending account deletion request")
    req = AccountDeletionRequest(
        user_id=current.id,
        user_email=current.email,
        reason=body.reason,
    )
    db.add(req); db.commit()
    return {"message": "Account deletion request submitted. An admin will review it shortly."}

# ── Citizen alerts ────────────────────────────────────────────────────────────

class AlertOut(BaseModel):
    id: str
    title: str
    message: str
    source_type: Optional[str]
    source_id: Optional[str]
    is_read: bool
    created_at: str

@app.get("/citizen/alerts", response_model=List[AlertOut])
def get_citizen_alerts(current: User = Depends(get_current_user), db: Session = Depends(get_db)):
    alerts = (
        db.query(Alert)
        .filter(Alert.user_id == current.id)
        .order_by(Alert.created_at.desc())
        .all()
    )
    return [
        AlertOut(
            id          = a.id,
            title       = a.title,
            message     = a.message,
            source_type = a.source_type,
            source_id   = a.source_id,
            is_read     = a.is_read,
            created_at  = a.created_at.isoformat() if a.created_at else "",
        )
        for a in alerts
    ]

@app.post("/citizen/alerts/{alert_id}/read", response_model=MessageOut)
def mark_alert_read(alert_id: str, current: User = Depends(get_current_user), db: Session = Depends(get_db)):
    alert = db.get(Alert, alert_id)
    if not alert or alert.user_id != current.id:
        raise HTTPException(404, "Alert not found")
    alert.is_read = True
    db.commit()
    return {"message": "Alert marked as read"}

# ─────────────────────────────────────────────────────────────────────────────

@app.get("/admin/account-deletion-requests", response_model=List[AdminDeletionRequestOut])
def admin_list_deletion_requests(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    requests = db.query(AccountDeletionRequest).order_by(AccountDeletionRequest.requested_at.desc()).all()
    return [_deletion_request_out(r) for r in requests]

@app.patch("/admin/account-deletion-requests/{request_id}/approve", response_model=MessageOut)
def admin_approve_deletion(
    request_id: str,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    req = db.get(AccountDeletionRequest, request_id)
    if not req:
        raise HTTPException(404, "Request not found")
    if req.status != "PENDING":
        raise HTTPException(400, "Request is not pending")
    user = db.get(User, req.user_id)
    if user:
        user_complaints = db.query(Complaint).filter(Complaint.user_id == req.user_id).all()
        for c in user_complaints:
            if c.media_path:
                delete_file(COMPLAINT_BUCKET, c.media_path)
            db.delete(c)
        # Delete user's surveys and their damage instances
        for s in db.query(Survey).filter(Survey.user_id == req.user_id).all():
            db.query(SurveyDamageInstance).filter(SurveyDamageInstance.survey_id == s.id).delete()
            db.delete(s)
        db.delete(user)
    req.status = "APPROVED"
    db.commit()
    return {"message": f"Account for {req.user_email} has been deleted"}

@app.patch("/admin/account-deletion-requests/{request_id}/reject", response_model=MessageOut)
def admin_reject_deletion(
    request_id: str,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    req = db.get(AccountDeletionRequest, request_id)
    if not req:
        raise HTTPException(404, "Request not found")
    if req.status != "PENDING":
        raise HTTPException(400, "Request is not pending")
    req.status = "REJECTED"
    db.commit()
    return {"message": "Account deletion request rejected"}

def _deletion_request_out(r: AccountDeletionRequest) -> dict:
    return {
        "id": r.id,
        "user_id": r.user_id,
        "user_email": r.user_email,
        "reason": r.reason,
        "requested_at": r.requested_at.isoformat() if r.requested_at else "",
        "status": r.status,
    }


# ── Analytics endpoints ────────────────────────────────────────────────────────

def _epoch_to_str(epoch_ms: int) -> str:
    return datetime.fromtimestamp(epoch_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


_UNICODE_MAP = str.maketrans({
    "—": "-", "–": "-",          # em/en dash
    "‘": "'", "’": "'",          # curly single quotes
    "“": '"', "”": '"',          # curly double quotes
    "…": "...",                       # ellipsis
    "·": "*", "•": "*",          # bullets
    " ": " ",                         # non-breaking space
})

def _safe(text: str) -> str:
    """Replace common Unicode characters with latin-1 equivalents for fpdf."""
    return text.translate(_UNICODE_MAP).encode("latin-1", errors="replace").decode("latin-1")


def _pdf_write_markdown(pdf, text: str, font_size: int = 9):
    """Write text to PDF, rendering **bold** markers as bold font."""
    import re
    for line in text.split("\n"):
        if not line.strip():
            pdf.ln(3)
            continue
        parts = re.split(r"\*\*(.+?)\*\*", line)
        for i, part in enumerate(parts):
            if not part:
                continue
            pdf.set_font("Helvetica", "B" if i % 2 == 1 else "", font_size)
            pdf.write(5, _safe(part))
        pdf.ln()


@app.get("/admin/analytics/timeline", response_model=List[AnalyticsTimelinePoint])
def admin_analytics_timeline(
    from_ms:    int = Query(...),
    to_ms:      int = Query(...),
    granularity: str = Query("month"),  # "day", "week", "month"
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    from sqlalchemy import text as sa_text
    if granularity == "day":
        trunc, fmt = "day",   "YYYY-MM-DD"
    elif granularity == "week":
        trunc, fmt = "week",  "YYYY-MM-DD"
    else:
        trunc, fmt = "month", "YYYY-MM"

    sql = """
        SELECT
            to_char(date_trunc('{trunc}', to_timestamp(submitted_at / 1000.0)), '{fmt}') AS period,
            COUNT(*) AS cnt
        FROM {table}
        WHERE submitted_at >= :from_ms AND submitted_at <= :to_ms
        GROUP BY 1
        ORDER BY 1
    """
    complaint_rows = db.execute(sa_text(sql.format(trunc=trunc, fmt=fmt, table="complaints")),
                                {"from_ms": from_ms, "to_ms": to_ms}).fetchall()
    survey_rows    = db.execute(sa_text(sql.format(trunc=trunc, fmt=fmt, table="surveys")),
                                {"from_ms": from_ms, "to_ms": to_ms}).fetchall()

    complaint_map = {r.period: r.cnt for r in complaint_rows}
    survey_map    = {r.period: r.cnt for r in survey_rows}
    all_periods   = sorted(set(complaint_map) | set(survey_map))

    return [
        AnalyticsTimelinePoint(
            period=p,
            complaints=complaint_map.get(p, 0),
            surveys=survey_map.get(p, 0)
        )
        for p in all_periods
    ]


@app.get("/admin/analytics/damage-breakdown", response_model=List[DamageBreakdownPoint])
def admin_analytics_damage_breakdown(
    from_ms:    int = Query(...),
    to_ms:      int = Query(...),
    granularity: str = Query("month"),
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    from sqlalchemy import text as sa_text
    if granularity == "day":
        trunc, fmt = "day",   "YYYY-MM-DD"
    elif granularity == "week":
        trunc, fmt = "week",  "YYYY-MM-DD"
    else:
        trunc, fmt = "month", "YYYY-MM"

    complaint_rows = db.execute(sa_text(f"""
        SELECT
            to_char(date_trunc('{trunc}', to_timestamp(c.submitted_at / 1000.0)), '{fmt}') AS period,
            d.best_damage_type AS damage_type,
            COUNT(*) AS cnt
        FROM complaints c
        JOIN detection_results d
          ON d.source_type = 'COMPLAINT' AND d.source_id = c.id
        WHERE c.submitted_at >= :from_ms AND c.submitted_at <= :to_ms
          AND d.best_damage_type IS NOT NULL
        GROUP BY 1, 2
        ORDER BY 1, 3 DESC
    """), {"from_ms": from_ms, "to_ms": to_ms}).fetchall()

    survey_rows = db.execute(sa_text(f"""
        SELECT
            to_char(date_trunc('{trunc}', to_timestamp(s.submitted_at / 1000.0)), '{fmt}') AS period,
            sdi.damage_type,
            COUNT(*) AS cnt
        FROM survey_damage_instances sdi
        JOIN surveys s ON s.id = sdi.survey_id
        WHERE s.submitted_at >= :from_ms AND s.submitted_at <= :to_ms
        GROUP BY 1, 2
        ORDER BY 1, 3 DESC
    """), {"from_ms": from_ms, "to_ms": to_ms}).fetchall()

    combined: dict[tuple, int] = {}
    for r in list(complaint_rows) + list(survey_rows):
        key = (r.period, r.damage_type)
        combined[key] = combined.get(key, 0) + r.cnt

    return [
        DamageBreakdownPoint(period=k[0], damage_type=k[1], count=v)
        for k, v in sorted(combined.items())
    ]


@app.get("/admin/analytics/severity-trend", response_model=List[SeverityTrendPoint])
def admin_analytics_severity_trend(
    from_ms:    int = Query(...),
    to_ms:      int = Query(...),
    granularity: str = Query("month"),
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    from sqlalchemy import text as sa_text
    if granularity == "day":
        trunc, fmt = "day",   "YYYY-MM-DD"
    elif granularity == "week":
        trunc, fmt = "week",  "YYYY-MM-DD"
    else:
        trunc, fmt = "month", "YYYY-MM"

    complaint_rows = db.execute(sa_text(f"""
        SELECT
            to_char(date_trunc('{trunc}', to_timestamp(c.submitted_at / 1000.0)), '{fmt}') AS period,
            d.severity,
            COUNT(*) AS cnt
        FROM complaints c
        JOIN detection_results d
          ON d.source_type = 'COMPLAINT' AND d.source_id = c.id
        WHERE c.submitted_at >= :from_ms AND c.submitted_at <= :to_ms
          AND d.detected = true AND d.severity IS NOT NULL
        GROUP BY 1, 2
        ORDER BY 1, 2
    """), {"from_ms": from_ms, "to_ms": to_ms}).fetchall()

    survey_rows = db.execute(sa_text(f"""
        SELECT
            to_char(date_trunc('{trunc}', to_timestamp(s.submitted_at / 1000.0)), '{fmt}') AS period,
            sdi.severity,
            COUNT(*) AS cnt
        FROM survey_damage_instances sdi
        JOIN surveys s ON s.id = sdi.survey_id
        WHERE s.submitted_at >= :from_ms AND s.submitted_at <= :to_ms
          AND sdi.severity IS NOT NULL
        GROUP BY 1, 2
        ORDER BY 1, 2
    """), {"from_ms": from_ms, "to_ms": to_ms}).fetchall()

    combined: dict[tuple, int] = {}
    for r in list(complaint_rows) + list(survey_rows):
        key = (r.period, r.severity)
        combined[key] = combined.get(key, 0) + r.cnt

    return [
        SeverityTrendPoint(period=k[0], severity=k[1], count=v)
        for k, v in sorted(combined.items())
    ]


@app.post("/admin/reports/generate", response_model=ReportGenerateOut)
async def admin_generate_report(
    body: ReportGenerateIn,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    from_ms, to_ms = body.from_ms, body.to_ms

    complaint_q = db.query(Complaint).filter(
        Complaint.submitted_at >= from_ms, Complaint.submitted_at <= to_ms
    )
    if body.damage_type:
        complaint_q = complaint_q.filter(Complaint.damage_type == body.damage_type)
    complaints = complaint_q.all()

    surveys = db.query(Survey).filter(
        Survey.submitted_at >= from_ms, Survey.submitted_at <= to_ms
    ).all()

    status_counts: dict[str, int] = {}
    for c in complaints:
        status_counts[c.status] = status_counts.get(c.status, 0) + 1

    dtype_counts: dict[str, int] = {}
    confidences: list[float] = []
    for c in complaints:
        dr = db.query(DetectionResult).filter(
            DetectionResult.source_type == "COMPLAINT",
            DetectionResult.source_id == c.id
        ).first()
        if dr and dr.best_damage_type:
            dtype_counts[dr.best_damage_type] = dtype_counts.get(dr.best_damage_type, 0) + 1
        if dr and dr.best_confidence:
            confidences.append(float(dr.best_confidence))

    survey_ids = [s.id for s in surveys]
    survey_instances = db.query(SurveyDamageInstance).filter(
        SurveyDamageInstance.survey_id.in_(survey_ids)
    ).all() if survey_ids else []

    for inst in survey_instances:
        dtype_counts[inst.damage_type] = dtype_counts.get(inst.damage_type, 0) + 1
        if inst.best_confidence:
            confidences.append(float(inst.best_confidence))

    lat_lng_counts: dict[tuple, int] = {}
    for c in complaints:
        if c.latitude and c.longitude:
            key = (round(float(c.latitude), 3), round(float(c.longitude), 3))
            lat_lng_counts[key] = lat_lng_counts.get(key, 0) + 1
    top_areas = sorted(lat_lng_counts.items(), key=lambda x: -x[1])[:5]

    stats = {
        "total_complaints": len(complaints),
        "total_surveys": len(surveys),
        "status_breakdown": status_counts,
        "damage_type_breakdown": dtype_counts,
        "avg_confidence": round(sum(confidences) / len(confidences), 3) if confidences else None,
        "top_affected_areas": [{"lat": k[0], "lng": k[1], "count": v} for k, v in top_areas],
        "survey_damage_instances": len(survey_instances),
        "period": f"{_epoch_to_str(from_ms)} to {_epoch_to_str(to_ms)}",
    }

    report_text = ""
    if body.include_ai:
        try:
            import httpx
            api_key = settings.GROQ_API_KEY
            async with httpx.AsyncClient(verify=False, timeout=30.0) as client:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": "llama-3.3-70b-versatile",
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You are a government road infrastructure analyst for Haryana State. "
                                    "Generate a formal, concise road damage report in professional English. "
                                    "Structure it with: Executive Summary, Key Findings, Damage Analysis, and Recommendations. "
                                    "Be specific with numbers. Keep it under 400 words."
                                ),
                            },
                            {
                                "role": "user",
                                "content": f"Generate a road damage report based on this data:\n\n{_json.dumps(stats, indent=2)}",
                            },
                        ],
                        "max_tokens": 1024,
                    },
                )
                resp.raise_for_status()
                report_text = resp.json()["choices"][0]["message"]["content"] or ""
        except Exception as e:
            logging.getLogger("reports").error("Groq report generation failed: %s", e)
            report_text = f"[AI report unavailable: {e}]"

    return ReportGenerateOut(report_text=report_text, stats=stats)


class ExportReportIn(BaseModel):
    from_ms: int
    to_ms: int
    format: str = "csv"
    damage_type: str | None = None
    report_text: str = ""


@app.post("/admin/reports/export")
def admin_export_report(
    body: ExportReportIn,
    admin: User  = Depends(require_admin),
    db: Session  = Depends(get_db)
):
    import re as _re

    complaint_q = db.query(Complaint).filter(
        Complaint.submitted_at >= body.from_ms, Complaint.submitted_at <= body.to_ms
    )
    if body.damage_type:
        complaint_q = complaint_q.filter(Complaint.damage_type == body.damage_type)
    complaints = complaint_q.order_by(Complaint.submitted_at.desc()).all()

    survey_q = db.query(Survey).filter(
        Survey.submitted_at >= body.from_ms, Survey.submitted_at <= body.to_ms
    )
    surveys = survey_q.order_by(Survey.submitted_at.desc()).all()

    survey_ids = [s.id for s in surveys]
    damage_instances = (
        db.query(SurveyDamageInstance)
        .filter(SurveyDamageInstance.survey_id.in_(survey_ids))
        .order_by(SurveyDamageInstance.survey_id, SurveyDamageInstance.best_confidence.desc())
        .all()
        if survey_ids else []
    )
    # build a quick lookup: survey_id -> survey title
    survey_title_map = {s.id: s.title for s in surveys}

    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%d_%H-%M')
    clean_narrative = _re.sub(r"\*\*(.+?)\*\*", r"\1", body.report_text) if body.report_text else ""

    # ── Excel ─────────────────────────────────────────────────────────────────
    # ── PDF ───────────────────────────────────────────────────────────────────
    if body.format == "pdf":
        try:
            from fpdf import FPDF
        except ImportError:
            raise HTTPException(500, "fpdf2 not installed on server")

        pdf = FPDF(orientation="L", unit="mm", format="A4")  # landscape for wider tables
        pdf.set_auto_page_break(auto=True, margin=12)
        pdf.add_page()

        # Title block
        pdf.set_font("Helvetica", "B", 18)
        pdf.cell(0, 12, "Road Damage Inspection Report", ln=True, align="C")
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, _safe(f"Period: {_epoch_to_str(body.from_ms)}  to  {_epoch_to_str(body.to_ms)}"), ln=True, align="C")
        if body.damage_type:
            pdf.cell(0, 5, _safe(f"Filter: {body.damage_type.replace('_', ' ').title()}"), ln=True, align="C")
        pdf.ln(5)

        # Summary bar
        pdf.set_fill_color(21, 101, 192)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(0, 7,
                 _safe(f"  Complaints: {len(complaints)}     Surveys: {len(surveys)}     Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"),
                 ln=True, fill=True)
        pdf.set_text_color(0, 0, 0)
        pdf.ln(5)

        def _pdf_table(pdf, title: str, col_headers: list, col_widths: list, rows: list):
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_fill_color(232, 240, 254)
            pdf.cell(0, 8, _safe(f"  {title}"), ln=True, fill=True)
            pdf.ln(2)

            # Header row
            pdf.set_fill_color(21, 101, 192)
            pdf.set_text_color(255, 255, 255)
            pdf.set_font("Helvetica", "B", 8)
            for h, w in zip(col_headers, col_widths):
                pdf.cell(w, 8, _safe(h), border=1, align="C", fill=True)
            pdf.ln()
            pdf.set_text_color(0, 0, 0)

            # Data rows
            for i, row in enumerate(rows):
                if i % 2 == 0:
                    pdf.set_fill_color(227, 242, 253)
                else:
                    pdf.set_fill_color(255, 255, 255)
                pdf.set_font("Helvetica", "", 8)
                for val, w in zip(row, col_widths):
                    pdf.cell(w, 7, _safe(str(val)), border=1, align="C", fill=True)
                pdf.ln()
            pdf.ln(4)

        # Complaints table — landscape A4 usable width 277mm (297 - 2*10 margins)
        _pdf_table(
            pdf, "Complaints",
            ["ID (short)", "Title", "Damage Type", "Status", "Latitude", "Longitude", "Submitted By", "Date"],
            [20, 70, 32, 24, 22, 22, 60, 27],
            [[
                c.id[:8],
                (c.title or "")[:40],
                (c.damage_type or "").replace("_", " "),
                c.status or "",
                str(round(float(c.latitude), 4)) if c.latitude else "-",
                str(round(float(c.longitude), 4)) if c.longitude else "-",
                (c.user_email or "")[:32],
                _epoch_to_str(c.submitted_at)[:10],
            ] for c in complaints]
        )

        # Survey summary table
        _pdf_table(
            pdf, "Surveys",
            ["ID (short)", "Title", "Status", "Time of Day", "Duration (s)", "Surveyor", "Date"],
            [20, 80, 24, 26, 22, 78, 27],
            [[
                s.id[:8],
                (s.title or "")[:46],
                s.status or "",
                s.time_of_day or "-",
                str(int(s.duration_seconds)) if s.duration_seconds else "-",
                (s.user_email or "")[:38],
                _epoch_to_str(s.submitted_at)[:10],
            ] for s in surveys]
        )

        # Survey damage detections table (GPS-tagged)
        _pdf_table(
            pdf, "Survey Damage Detections",
            ["Survey ID", "Survey Title", "Damage Type", "Severity", "Confidence", "Latitude", "Longitude", "Detected At"],
            [20, 80, 36, 26, 24, 28, 28, 35],
            [[
                d.survey_id[:8],
                (survey_title_map.get(d.survey_id) or "")[:46],
                (d.damage_type or "").replace("_", " "),
                d.severity or "-",
                f"{round(d.best_confidence * 100, 1)}%" if d.best_confidence else "-",
                str(round(d.lat, 5)) if d.lat else "-",
                str(round(d.lng, 5)) if d.lng else "-",
                d.detected_at.strftime("%Y-%m-%d") if d.detected_at else "-",
            ] for d in damage_instances]
        )

        # AI narrative — after tables
        if body.report_text:
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_fill_color(232, 240, 254)
            pdf.cell(0, 8, "  AI Narrative", ln=True, fill=True)
            pdf.ln(2)
            # Strip any leading title line the LLM may have output (e.g. "Road Damage Report")
            import re as _re2
            narrative = body.report_text.strip()
            narrative = _re2.sub(
                r"^\*{0,2}[Rr]oad\s+[Dd]amage[^*\n]*\*{0,2}\s*\n?",
                "", narrative
            ).lstrip("\n")
            _pdf_write_markdown(pdf, narrative, font_size=9)
            pdf.ln(6)

        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(0, 7, _safe(
            f"End of Report - {len(complaints)} complaint(s), {len(surveys)} survey(s), {len(damage_instances)} damage detection(s)"
        ), ln=True, align="C")

        pdf_bytes = bytes(pdf.output())
        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={"Content-Disposition": f"attachment; filename=RoadDamageReport_{timestamp}.pdf"}
        )

    raise HTTPException(400, "format must be 'pdf'")
