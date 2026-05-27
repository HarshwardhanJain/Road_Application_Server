# storage.py — Supabase Storage helper
import httpx
from supabase import create_client
from settings import settings

_client = create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_KEY)

# Replace the storage httpx client with an HTTP/1.1 client to avoid stale
# HTTP/2 connection errors ("Server disconnected") on Supabase Storage.
# HTTP/2 multiplexes streams over one TCP connection; when that connection
# goes idle Supabase closes it server-side, but the client-side pool doesn't
# notice until the next request fails.  HTTP/1.1 uses one connection per
# request so there are no stale streams to trip over.
try:
    _old = _client.storage._client
    _client.storage._client = httpx.Client(
        http2=False,
        timeout=httpx.Timeout(300.0),
        base_url=_old.base_url,
        headers=dict(_old.headers),
    )
    del _old
except Exception:
    pass  # best-effort; original client stays if patching fails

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


def upload_detection_video(video_bytes: bytes, path: str) -> str:
    """Upload an annotated detection video to the detection-outputs bucket. Returns the path."""
    _client.storage.from_(DETECTION_BUCKET).upload(
        path, video_bytes,
        {"content-type": "video/mp4", "upsert": "true"}
    )
    return path


def list_analyzed_video_files(survey_id: str) -> list[str]:
    """Return storage paths of all annotated video files for a given survey.
    Only our annotated videos are ever written to this folder so no extension
    filter is needed (and filtering would break if source chunks use .mov/.avi).
    """
    import logging as _logging
    _log = _logging.getLogger(__name__)
    prefix = f"surveys/{survey_id}"
    files  = _list_files(DETECTION_BUCKET, prefix)
    _log.info("list_analyzed_video_files(%s): prefix=%s found=%s", survey_id, prefix, files)
    return files


def get_signed_url(bucket: str, path: str, expires_in: int = 3600) -> str:
    """Generate a signed URL valid for `expires_in` seconds (default 1 hour)."""
    res = _client.storage.from_(bucket).create_signed_url(path, expires_in)
    # supabase-py returns "signedURL" in older versions, "signedUrl" in newer ones
    return res.get("signedURL") or res.get("signedUrl") or res["signedURL"]


def _list_files(bucket: str, prefix: str) -> list[str]:
    """List all file paths under prefix in bucket. Handles supabase-py v1 (list returns list)
    and v2 (list returns StorageResponse with .data).
    Raises RuntimeError if Supabase reports an error so callers can log it clearly.
    """
    import logging as _logging
    _log = _logging.getLogger(__name__)
    try:
        res = _client.storage.from_(bucket).list(prefix)
    except Exception as exc:
        raise RuntimeError(f"_list_files({bucket!r}, {prefix!r}) raised: {exc}") from exc

    # supabase-py v2: StorageResponse(data=..., error=...)
    if hasattr(res, "error") and res.error:
        raise RuntimeError(f"_list_files({bucket!r}, {prefix!r}) Supabase error: {res.error}")

    files = res.data if hasattr(res, "data") else res
    if not files:
        _log.info("_list_files(%s, %s): no files found (empty response)", bucket, prefix)
        return []
    result = [f"{prefix}/{f['name']}" for f in files
              if f.get("name") and f["name"] != ".emptyFolderPlaceholder"]
    _log.info("_list_files(%s, %s): %d file(s) -> %s", bucket, prefix, len(result), result)
    return result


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
    """Download and parse all GPS JSON files for a survey from the GPS bucket.
    Points are sorted by timestamp so multi-chunk surveys draw a continuous track
    regardless of the order Supabase returns the files (alphabetical by UUID, not chronological).
    """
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
        return sorted(points, key=lambda p: p.get("timestamp", 0))
    except Exception:
        return []
