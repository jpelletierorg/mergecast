"""YouTube upload utilities using YouTube Data API v3."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, cast

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

log = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
UPLOAD_CHUNK_SIZE = 8 * 1024 * 1024


def _get_youtube_client(
    client_secrets_file: str | Path,
    token_file: str | Path,
):
    client_secrets_file = Path(client_secrets_file)
    token_file = Path(token_file)
    token_file.parent.mkdir(parents=True, exist_ok=True)

    if not client_secrets_file.exists():
        raise FileNotFoundError(
            f"YouTube client secrets not found: {client_secrets_file}"
        )

    creds: Credentials | None = None
    if token_file.exists():
        creds = Credentials.from_authorized_user_file(str(token_file), SCOPES)

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    elif not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(
            str(client_secrets_file), SCOPES
        )
        creds = flow.run_local_server(port=0)

    if creds is None:
        raise RuntimeError("Failed to acquire YouTube OAuth credentials")

    token_file.write_text(cast(Any, creds).to_json())
    return build("youtube", "v3", credentials=creds)


def upload_video(
    video_path: str | Path,
    title: str,
    description: str,
    client_secrets_file: str | Path,
    token_file: str | Path,
    thumbnail_path: str | Path | None = None,
    privacy_status: str = "public",
    tags: list[str] | None = None,
    category_id: str = "22",
    playlist_id: str | None = None,
) -> str:
    """Upload a video to YouTube and return the video ID."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    youtube = _get_youtube_client(client_secrets_file, token_file)

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "categoryId": category_id,
            "tags": tags or [],
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }

    log.info("Starting YouTube upload: %s", video_path)
    media = MediaFileUpload(
        str(video_path),
        chunksize=UPLOAD_CHUNK_SIZE,
        resumable=True,
    )
    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )

    response = None
    while response is None:
        status, response = request.next_chunk(num_retries=5)
        if status is not None:
            log.info("YouTube upload progress: %.1f%%", status.progress() * 100)

    video_id = response["id"]
    log.info("YouTube upload complete: https://www.youtube.com/watch?v=%s", video_id)

    if thumbnail_path:
        thumb = Path(thumbnail_path)
        if not thumb.exists():
            raise FileNotFoundError(f"Thumbnail file not found: {thumb}")
        youtube.thumbnails().set(
            videoId=video_id, media_body=MediaFileUpload(str(thumb))
        ).execute()
        log.info("Thumbnail uploaded: %s", thumb)

    if playlist_id:
        youtube.playlistItems().insert(
            part="snippet",
            body={
                "snippet": {
                    "playlistId": playlist_id,
                    "resourceId": {"kind": "youtube#video", "videoId": video_id},
                }
            },
        ).execute()
        log.info("Added to playlist: %s", playlist_id)

    return video_id


def save_upload_manifest(
    path: str | Path,
    *,
    title: str,
    video_id: str,
    video_path: str,
    thumbnail_path: str | None,
    privacy_status: str,
) -> Path:
    """Persist upload metadata to a JSON file for operator tracking."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "title": title,
        "video_id": video_id,
        "youtube_url": f"https://www.youtube.com/watch?v={video_id}",
        "video_path": video_path,
        "thumbnail_path": thumbnail_path,
        "privacy_status": privacy_status,
    }
    path.write_text(json.dumps(payload, indent=2))
    return path
