"""CLI entry point for mergecast."""

from __future__ import annotations

import asyncio
from datetime import datetime
import logging
import os
import sys
from pathlib import Path

import typer
from dotenv import load_dotenv

app = typer.Typer(
    name="mergecast",
    help="Merge multiple podcasts into a single condensed audio briefing.",
)

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"


def _split_tags(tags: str) -> list[str]:
    return [tag.strip() for tag in tags.split(",") if tag.strip()]


def _configure_logging() -> None:
    """Set up logging with timestamps for all mergecast modules."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root = logging.getLogger("mergecast")
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    # Quiet noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("assemblyai").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


@app.command()
def main(
    sources: Path = typer.Argument(
        ...,
        help="Path to a text file containing RSS feed URLs, one per line.",
        exists=True,
        readable=True,
    ),
    target_time_minutes: int = typer.Option(
        45,
        "--target-time-minutes",
        "-t",
        help="Target duration of the mergecast in minutes.",
        min=5,
        max=120,
    ),
    output_dir: str = typer.Option(
        "output",
        "--output-dir",
        "-o",
        help="Directory to save the generated script and audio.",
    ),
    script_only: bool = typer.Option(
        False,
        "--script-only",
        "-s",
        help="Only generate the script, skip audio generation.",
    ),
    tts_concurrency: int = typer.Option(
        1,
        "--tts-concurrency",
        help="Number of concurrent TTS chunk requests (1 = sequential).",
        min=1,
        max=8,
    ),
    with_video: bool = typer.Option(
        False,
        "--with-video",
        help="Generate a YouTube-ready MP4 after audio generation.",
    ),
    video_background: Path = typer.Option(
        Path("assets/background-youtube-1920x1080.png"),
        "--video-background",
        help="Background image used when generating video.",
    ),
    video_title: str = typer.Option(
        "Mergecast",
        "--video-title",
        help="Top-left title text for generated video.",
    ),
) -> None:
    """Generate a mergecast from podcast RSS feeds."""
    load_dotenv()
    _configure_logging()

    from mergecast.pipeline import run_pipeline

    asyncio.run(
        run_pipeline(
            sources_file=str(sources),
            target_minutes=target_time_minutes,
            output_dir=output_dir,
            script_only=script_only,
            tts_concurrency=tts_concurrency,
            with_video=with_video,
            video_background=str(video_background),
            video_title=video_title,
        )
    )


@app.command("video")
def video_command(
    audio: Path = typer.Argument(
        ...,
        help="Path to mergecast audio file (.mp3).",
        exists=True,
        readable=True,
    ),
    background: Path = typer.Argument(
        ...,
        help="Path to background image.",
        exists=True,
        readable=True,
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output video path (.mp4). Defaults next to audio file.",
    ),
    title: str = typer.Option(
        "Mergecast",
        "--title",
        help="Top-left title text.",
    ),
    generation_date: str = typer.Option(
        datetime.now().strftime("%B %d, %Y"),
        "--generation-date",
        help="Date label burned into the video.",
    ),
) -> None:
    """Generate a YouTube-ready mergecast video from audio + background."""
    _configure_logging()

    from mergecast.video import generate_video

    output_path = output or audio.with_suffix(".mp4")
    generate_video(
        audio_path=audio,
        background_path=background,
        output_path=output_path,
        title=title,
        generation_date=generation_date,
    )


@app.command("upload")
def upload_command(
    video: Path = typer.Argument(
        ...,
        help="Path to video file (.mp4).",
        exists=True,
        readable=True,
    ),
    title: str = typer.Option(..., "--title", help="YouTube video title."),
    description: str = typer.Option(
        "",
        "--description",
        help="YouTube video description text.",
    ),
    description_file: Path | None = typer.Option(
        None,
        "--description-file",
        help="Optional text file containing full video description.",
    ),
    thumbnail: Path | None = typer.Option(
        None,
        "--thumbnail",
        help="Optional thumbnail image path.",
    ),
    privacy: str = typer.Option(
        "public",
        "--privacy",
        help="YouTube privacy status: public, unlisted, or private.",
    ),
    playlist_id: str | None = typer.Option(
        None,
        "--playlist-id",
        help="Optional playlist ID to add uploaded video.",
    ),
    category_id: str = typer.Option(
        "22",
        "--category-id",
        help="YouTube category ID (22 = People & Blogs).",
    ),
    tags: str = typer.Option(
        "mergecast,podcast summary,podcast digest,ai generated briefing,long form audio",
        "--tags",
        help="Comma-separated YouTube tags.",
    ),
    client_secrets_file: Path = typer.Option(
        Path("client_secret.json"),
        "--client-secrets-file",
        help="Google OAuth client secrets file.",
    ),
    token_file: Path = typer.Option(
        Path(".mergecast/youtube_token.json"),
        "--token-file",
        help="Path to store reusable YouTube OAuth token.",
    ),
) -> None:
    """Upload an existing video file to YouTube."""
    load_dotenv()
    _configure_logging()

    from mergecast.youtube import save_upload_manifest, upload_video

    final_description = description
    if description_file is not None:
        final_description = description_file.read_text().strip()

    if not final_description:
        raise typer.BadParameter("Provide --description or --description-file")

    video_id = upload_video(
        video_path=video,
        title=title,
        description=final_description,
        client_secrets_file=client_secrets_file,
        token_file=token_file,
        thumbnail_path=thumbnail,
        privacy_status=privacy,
        tags=_split_tags(tags),
        category_id=category_id,
        playlist_id=playlist_id,
    )
    manifest_path = video.with_name(f"{video.stem}_upload.json")
    save_upload_manifest(
        manifest_path,
        title=title,
        video_id=video_id,
        video_path=str(video),
        thumbnail_path=str(thumbnail) if thumbnail else None,
        privacy_status=privacy,
    )
    typer.echo(f"Uploaded: https://www.youtube.com/watch?v={video_id}")
    typer.echo(f"Manifest: {manifest_path}")


@app.command("publish")
def publish_command(
    sources: Path = typer.Argument(
        ...,
        help="Path to source RSS feed file.",
        exists=True,
        readable=True,
    ),
    target_time_minutes: int = typer.Option(
        45,
        "--target-time-minutes",
        "-t",
        help="Target duration of generated mergecast in minutes.",
        min=5,
        max=120,
    ),
    output_dir: str = typer.Option(
        "output",
        "--output-dir",
        "-o",
        help="Directory for generated script/audio/video assets.",
    ),
    tts_concurrency: int = typer.Option(
        3,
        "--tts-concurrency",
        help="Concurrent TTS chunk requests.",
        min=1,
        max=8,
    ),
    video_background: Path = typer.Option(
        Path("assets/background-youtube-1920x1080.png"),
        "--video-background",
        help="Background image used for the generated video.",
    ),
    video_title: str = typer.Option(
        "Mergecast",
        "--video-title",
        help="Title text rendered on video and thumbnail.",
    ),
    thumbnail_background: Path | None = typer.Option(
        None,
        "--thumbnail-background",
        help="Optional separate background image for thumbnail generation.",
    ),
    youtube_title: str | None = typer.Option(
        None,
        "--youtube-title",
        help="Override strict default YouTube title template.",
    ),
    youtube_description: str | None = typer.Option(
        None,
        "--youtube-description",
        help="Override strict default YouTube description template.",
    ),
    privacy: str = typer.Option(
        "public",
        "--privacy",
        help="YouTube privacy status: public, unlisted, or private.",
    ),
    playlist_id: str | None = typer.Option(
        None,
        "--playlist-id",
        help="Optional playlist ID to add uploaded video.",
    ),
    category_id: str = typer.Option(
        "22",
        "--category-id",
        help="YouTube category ID (22 = People & Blogs).",
    ),
    tags: str = typer.Option(
        "mergecast,podcast summary,podcast digest,ai generated briefing,long form audio",
        "--tags",
        help="Comma-separated YouTube tags.",
    ),
    client_secrets_file: Path = typer.Option(
        Path(os.environ.get("YOUTUBE_CLIENT_SECRETS_FILE", "client_secret.json")),
        "--client-secrets-file",
        help="Google OAuth client secrets file.",
    ),
    token_file: Path = typer.Option(
        Path(os.environ.get("YOUTUBE_TOKEN_FILE", ".mergecast/youtube_token.json")),
        "--token-file",
        help="Path to store reusable YouTube OAuth token.",
    ),
) -> None:
    """Generate mergecast assets and immediately upload to YouTube."""
    load_dotenv()
    _configure_logging()

    from mergecast.publish import run_publish_workflow

    video_id, manifest_path = asyncio.run(
        run_publish_workflow(
            sources_file=str(sources),
            target_minutes=target_time_minutes,
            output_dir=output_dir,
            tts_concurrency=tts_concurrency,
            video_background=str(video_background),
            video_title=video_title,
            thumbnail_background=str(thumbnail_background)
            if thumbnail_background
            else None,
            title=youtube_title,
            description=youtube_description,
            privacy_status=privacy,
            playlist_id=playlist_id,
            category_id=category_id,
            tags=_split_tags(tags),
            client_secrets_file=str(client_secrets_file),
            token_file=str(token_file),
        )
    )

    typer.echo(f"Uploaded: https://www.youtube.com/watch?v={video_id}")
    typer.echo(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    app()
