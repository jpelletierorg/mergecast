"""CLI entry point for mergecast."""

from __future__ import annotations

import asyncio
import logging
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
        )
    )


if __name__ == "__main__":
    app()
