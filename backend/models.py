# models.py
from sqlalchemy import Column, String, Boolean, DateTime, Float, Integer, BigInteger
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
    status = Column(String, default="PENDING", nullable=False)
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
    status = Column(String, default="ACTIVE", nullable=False)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    submitted_at = Column(BigInteger, nullable=False)   # epoch ms


class AccountDeletionRequest(Base):
    __tablename__ = "account_deletion_requests"
    id = Column(String, primary_key=True, default=gen_uuid)
    user_id = Column(String, nullable=False, index=True)
    user_email = Column(String, nullable=False)
    reason = Column(String, nullable=True)
    requested_at = Column(DateTime(timezone=True), server_default=func.now())
    status = Column(String, default="PENDING", nullable=False)  # PENDING, APPROVED, REJECTED
