"""Manual publish workflow: generate assets and upload to YouTube."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path

from mergecast.metadata import DEFAULT_TAGS, build_description, build_title
from mergecast.pipeline import run_pipeline
from mergecast.thumbnail import generate_thumbnail
from mergecast.youtube import save_upload_manifest, upload_video

log = logging.getLogger(__name__)


async def run_publish_workflow(
    sources_file: str,
    target_minutes: int,
    output_dir: str,
    tts_concurrency: int,
    video_background: str,
    video_title: str,
    thumbnail_background: str | None,
    title: str | None,
    description: str | None,
    privacy_status: str,
    playlist_id: str | None,
    category_id: str,
    tags: list[str] | None,
    client_secrets_file: str,
    token_file: str,
) -> tuple[str, Path]:
    """Generate mergecast assets, then upload resulting video to YouTube."""
    result = await run_pipeline(
        sources_file=sources_file,
        target_minutes=target_minutes,
        output_dir=output_dir,
        script_only=False,
        tts_concurrency=tts_concurrency,
        with_video=True,
        video_background=video_background,
        video_title=video_title,
    )

    if result.video_path is None:
        raise RuntimeError("Pipeline completed without generating a video file")

    video_path = Path(result.video_path)
    date_now = datetime.now()
    final_title = title or build_title(date_now)
    final_description = description or build_description(
        result.sources,
        target_minutes=target_minutes,
        generation_date=date_now,
    )

    thumbnail_source = thumbnail_background or video_background
    thumbnail_path = video_path.with_name(f"{video_path.stem}_thumbnail.png")
    generate_thumbnail(
        background_path=thumbnail_source,
        output_path=thumbnail_path,
        title=video_title,
        generation_date=date_now.strftime("%B %d, %Y"),
    )

    video_id = await asyncio.to_thread(
        upload_video,
        video_path,
        final_title,
        final_description,
        client_secrets_file,
        token_file,
        str(thumbnail_path),
        privacy_status,
        tags or DEFAULT_TAGS,
        category_id,
        playlist_id,
    )

    manifest_path = video_path.with_name(f"{video_path.stem}_upload.json")
    save_upload_manifest(
        manifest_path,
        title=final_title,
        video_id=video_id,
        video_path=str(video_path),
        thumbnail_path=str(thumbnail_path),
        privacy_status=privacy_status,
    )
    log.info("Upload manifest saved: %s", manifest_path)
    return video_id, manifest_path
