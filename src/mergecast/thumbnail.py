"""Thumbnail generation for YouTube uploads."""

from __future__ import annotations

import logging
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)


def _escape_drawtext(text: str) -> str:
    escaped = text.replace("\\", r"\\")
    escaped = escaped.replace(":", r"\:")
    escaped = escaped.replace("'", r"\'")
    escaped = escaped.replace("%", r"\%")
    return escaped


def generate_thumbnail(
    background_path: str | Path,
    output_path: str | Path,
    title: str = "Mergecast",
    generation_date: str | None = None,
) -> Path:
    """Generate a simple 1280x720 thumbnail from a background image."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed or not available in PATH")

    background_path = Path(background_path)
    output_path = Path(output_path)

    if not background_path.exists():
        raise FileNotFoundError(f"Background image not found: {background_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    generation_date = generation_date or datetime.now().strftime("%B %d, %Y")

    title_text = _escape_drawtext(title)
    date_text = _escape_drawtext(generation_date)
    vf = (
        "scale=1280:720,"
        "drawbox=x=0:y=0:w=iw:h=200:color=black@0.35:t=fill,"
        f"drawtext=text='{title_text}':x=46:y=52:fontsize=72:"
        "fontcolor=white:shadowcolor=black@0.85:shadowx=3:shadowy=3,"
        f"drawtext=text='{date_text}':x=50:y=130:fontsize=38:"
        "fontcolor=white@0.93:shadowcolor=black@0.85:shadowx=2:shadowy=2"
    )

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(background_path),
        "-vf",
        vf,
        "-frames:v",
        "1",
        str(output_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "ffmpeg thumbnail generation failed:\n"
            f"stdout:\n{result.stdout}\n\n"
            f"stderr:\n{result.stderr}"
        )

    log.info("Thumbnail generated: %s", output_path)
    return output_path
