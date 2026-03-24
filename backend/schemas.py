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
