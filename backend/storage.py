# storage.py — Supabase Storage helper
from supabase import create_client
from settings import settings

_client = create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_KEY)

COMPLAINT_BUCKET  = "complaint-photos"
SURVEY_BUCKET     = "survey-videos"
SURVEY_GPS_BUCKET = "survey-gps"
DETECTION_BUCKET  = "detection-outputs"


def upload_complaint_photo(file_bytes: bytes, filename: str) -> str:
    """Upload a complaint photo. Returns the storage path."""
    path = f"complaints/{filename}"
    _client.storage.from_(COMPLAINT_BUCKET).upload(
        path, file_bytes,
        {"content-type": "image/jpeg", "upsert": "true"}
    )
    return path


def upload_survey_video(file_bytes: bytes, filename: str, user_id: str, survey_id: str) -> str:
    """Upload a survey video chunk. Returns the storage path."""
    path = f"{user_id}/{survey_id}/{filename}"
    _client.storage.from_(SURVEY_BUCKET).upload(
        path, file_bytes,
        {"content-type": "video/mp4", "upsert": "true"}
    )
    return path


def upload_survey_gps(file_bytes: bytes, filename: str, user_id: str, survey_id: str) -> str:
    """Upload a survey GPS JSON file. Returns the storage path."""
    path = f"{user_id}/{survey_id}/{filename}"
    _client.storage.from_(SURVEY_GPS_BUCKET).upload(
        path, file_bytes,
        {"content-type": "application/json", "upsert": "true"}
    )
    return path


def upload_detection_image(image_bytes: bytes, path: str) -> str:
    """Upload an annotated detection image to the detection-outputs bucket. Returns the path."""
    _client.storage.from_(DETECTION_BUCKET).upload(
        path, image_bytes,
        {"content-type": "image/jpeg", "upsert": "true"}
    )
    return path


def get_signed_url(bucket: str, path: str, expires_in: int = 3600) -> str:
    """Generate a signed URL valid for `expires_in` seconds (default 1 hour)."""
    res = _client.storage.from_(bucket).create_signed_url(path, expires_in)
    # supabase-py returns "signedURL" in older versions, "signedUrl" in newer ones
    return res.get("signedURL") or res.get("signedUrl") or res["signedURL"]


def _list_files(bucket: str, prefix: str) -> list[str]:
    """List all file paths under prefix in bucket. Handles supabase-py v1 (list returns list)
    and v2 (list returns StorageResponse with .data)."""
    res = _client.storage.from_(bucket).list(prefix)
    files = res.data if hasattr(res, "data") else res
    if not files:
        return []
    return [f"{prefix}/{f['name']}" for f in files if f.get("name") and f["name"] != ".emptyFolderPlaceholder"]


def list_survey_files(user_id: str, survey_id: str) -> list[str]:
    """Return storage paths of all video files for a given survey."""
    return _list_files(SURVEY_BUCKET, f"{user_id}/{survey_id}")


def list_survey_gps_files(user_id: str, survey_id: str) -> list[str]:
    """Return storage paths of all GPS JSON files for a given survey."""
    return _list_files(SURVEY_GPS_BUCKET, f"{user_id}/{survey_id}")


def delete_file(bucket: str, path: str) -> None:
    """Delete a file from storage."""
    _client.storage.from_(bucket).remove([path])


def download_survey_gps(user_id: str, survey_id: str) -> list:
    """Download and parse all GPS JSON files for a survey from the GPS bucket."""
    import json
    prefix = f"{user_id}/{survey_id}"
    try:
        res = _client.storage.from_(SURVEY_GPS_BUCKET).list(prefix)
        files = res.data if hasattr(res, "data") else res
        points = []
        for f in (files or []):
            if f.get("name") and f["name"].endswith("_gps.json"):
                path = f"{prefix}/{f['name']}"
                data = _client.storage.from_(SURVEY_GPS_BUCKET).download(path)
                pts = json.loads(data)
                points.extend(pts)
        return points
    except Exception:
        return []
