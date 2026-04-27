# settings.py
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    DATABASE_URL: str
    SUPABASE_URL: str
    SUPABASE_SERVICE_KEY: str
    JWT_SECRET: str = "change_me"
    JWT_ALG: str = "HS256"
    ACCESS_EXPIRE_MIN: int = 60
    GROQ_API_KEY: str = ""

    class Config:
        env_file = ".env"

settings = Settings()
