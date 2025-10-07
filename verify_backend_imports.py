# verify_backend_imports.py
import fastapi, uvicorn, sqlalchemy, pydantic
import passlib, jose, pydantic_settings

print("FastAPI:", fastapi.__version__)
print("Uvicorn:", uvicorn.__version__)
print("SQLAlchemy:", sqlalchemy.__version__)
print("Pydantic:", pydantic.__version__)
print("Passlib:", passlib.__version__)
print("python-jose:", jose.__version__)
print("pydantic-settings:", pydantic_settings.__version__)
print("OK ✅")
