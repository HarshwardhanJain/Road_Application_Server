# main.py
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import jwt, JWTError
from sqlalchemy.orm import Session
from database import Base, engine, get_db
from models import User
from schemas import RegisterIn, RegisterOut, LoginIn, TokenOut, MeOut
from auth import hash_password, verify_password, create_access_token
from settings import settings

app = FastAPI(title="Auth API")
Base.metadata.create_all(bind=engine)
bearer = HTTPBearer()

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
    return user

@app.get("/health")
def health():
    return {"status": "ok"}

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
