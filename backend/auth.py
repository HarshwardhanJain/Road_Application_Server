# auth.py
from datetime import datetime, timedelta
from passlib.hash import bcrypt
from jose import jwt
from settings import settings

MAX_BCRYPT_LENGTH = 72

def hash_password(p: str) -> str:
    return bcrypt.hash(p[:MAX_BCRYPT_LENGTH])

def verify_password(p: str, h: str) -> bool:
    return bcrypt.verify(p[:MAX_BCRYPT_LENGTH], h)

def create_access_token(sub: str, minutes: int = settings.ACCESS_EXPIRE_MIN) -> tuple[str,int]:
    exp = datetime.utcnow() + timedelta(minutes=minutes)
    payload = {"sub": sub, "exp": exp}
    token = jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALG)
    return token, minutes
