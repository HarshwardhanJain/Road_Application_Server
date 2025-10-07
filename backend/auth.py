from datetime import datetime, timedelta
from passlib.hash import bcrypt
from jose import jwt
from settings import settings

def hash_password(p: str) -> str:
    return bcrypt.hash(p)

def verify_password(p: str, h: str) -> bool:
    return bcrypt.verify(p, h)

def create_access_token(sub: str, minutes: int = settings.ACCESS_EXPIRE_MIN) -> tuple[str,int]:
    exp = datetime.utcnow() + timedelta(minutes=minutes)
    payload = {"sub": sub, "exp": exp}
    token = jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALG)
    return token, minutes
