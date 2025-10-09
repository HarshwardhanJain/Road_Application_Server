# settings.py
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    JWT_SECRET: str = "change_me"
    JWT_ALG: str = "HS256"
    ACCESS_EXPIRE_MIN: int = 60

settings = Settings()
