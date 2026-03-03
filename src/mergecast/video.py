"""Video rendering for YouTube uploads.

Composes a 1920x1080 MP4 from:
- a static background image
- a mergecast audio track
- overlaid title + generation date text
- animated audio waveform visualization
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)


def _escape_drawtext(text: str) -> str:
    """Escape text for ffmpeg drawtext filter."""
    escaped = text.replace("\\", r"\\")
    escaped = escaped.replace(":", r"\:")
    escaped = escaped.replace("'", r"\'")
    escaped = escaped.replace("%", r"\%")
    return escaped


def _build_filter_complex(title: str, generation_date: str) -> str:
    """Build ffmpeg filter graph for overlays + waveform."""
    title_text = _escape_drawtext(title)
    date_text = _escape_drawtext(f"Generated {generation_date}")

    return (
        "[0:v]scale=1920:1080,format=rgba[bg];"
        "[1:a]aformat=channel_layouts=mono,"
        "showwaves=s=1920x180:mode=line:rate=30:colors=0x4de3ff@0.95,"
        "format=rgba[wave];"
        "[bg]drawbox=x=0:y=848:w=iw:h=232:color=black@0.32:t=fill,"
        f"drawtext=text='{title_text}':x=68:y=56:fontsize=72:"
        "fontcolor=white:shadowcolor=black@0.9:shadowx=3:shadowy=3,"
        f"drawtext=text='{date_text}':x=72:y=142:fontsize=36:"
        "fontcolor=white@0.92:shadowcolor=black@0.9:shadowx=2:shadowy=2"
        "[base];"
        "[base][wave]overlay=x=0:y=868:format=auto,format=yuv420p[v]"
    )


def generate_video(
    audio_path: str | Path,
    background_path: str | Path,
    output_path: str | Path,
    title: str = "Mergecast",
    generation_date: str | None = None,
) -> Path:
    """Generate a YouTube-ready MP4 from mergecast audio and background art."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed or not available in PATH")

    audio_path = Path(audio_path)
    background_path = Path(background_path)
    output_path = Path(output_path)

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not background_path.exists():
        raise FileNotFoundError(f"Background image not found: {background_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if generation_date is None:
        generation_date = datetime.now().strftime("%B %d, %Y")

    filter_complex = _build_filter_complex(title=title, generation_date=generation_date)

    command = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-framerate",
        "30",
        "-i",
        str(background_path),
        "-i",
        str(audio_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(output_path),
    ]

    log.info("Generating video: %s", output_path)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "ffmpeg video generation failed:\n"
            f"stdout:\n{result.stdout}\n\n"
            f"stderr:\n{result.stderr}"
        )

    log.info("Video generation complete: %s", output_path)
    return output_path
