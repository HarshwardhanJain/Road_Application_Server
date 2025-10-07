# check_deps.py
import importlib.util
import pkg_resources
import sys

# Core dependencies required for FastAPI backend
required = {
    "fastapi",
    "uvicorn",
    "sqlalchemy",
    "passlib",
    "python-jose",
    "pydantic",
    "pydantic-settings"
}

print("========= PYTHON ENVIRONMENT CHECK =========")
print(f"Python: {sys.version.split()[0]}")
print()

installed = {pkg.key: pkg.version for pkg in pkg_resources.working_set}

print("Installed packages:")
for name, version in sorted(installed.items()):
    print(f"  {name:<25} {version}")

print("\n--------------------------------------------")
print("Required backend libraries status:\n")

for dep in sorted(required):
    if dep in installed:
        print(f"✅ {dep:<20} v{installed[dep]}")
    else:
        print(f"❌ {dep:<20} (not installed)")
        
print("\nTo install missing ones:")
print("  pip install fastapi uvicorn[standard] sqlalchemy passlib[bcrypt] python-jose[cryptography] pydantic-settings")
print("============================================")
