"""Pipeline orchestrator: ties all stages together."""

from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path

from mergecast.feed import fetch_all_episodes
from mergecast.models import MergecastResult, MergecastScript
from mergecast.summarize import generate_script
from mergecast.transcribe import transcribe_all
from mergecast.tts import generate_audio
from mergecast.video import generate_video

log = logging.getLogger(__name__)


def _save_script(script: MergecastScript, output_dir: Path, timestamp: str) -> Path:
    """Save the mergecast script as a markdown file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    script_path = output_dir / f"mergecast_{timestamp}.md"

    content_parts = [
        f"# Mergecast - {timestamp}\n",
        "## Introduction\n",
        script.introduction + "\n",
    ]
    for section in script.sections:
        content_parts.append(f"\n## {section.heading}\n")
        content_parts.append(section.content + "\n")
    content_parts.append("\n## Conclusion\n")
    content_parts.append(script.conclusion + "\n")

    script_path.write_text("\n".join(content_parts))
    return script_path


async def run_pipeline(
    sources_file: str,
    target_minutes: int = 45,
    output_dir: str = "output",
    script_only: bool = False,
    tts_concurrency: int = 1,
    with_video: bool = False,
    video_background: str = "assets/background-youtube-1920x1080.png",
    video_title: str = "Mergecast",
) -> MergecastResult:
    """Run the full mergecast pipeline.

    1. Parse RSS feeds (concurrent)
    2. Transcribe episodes via AssemblyAI (concurrent)
    3. Generate summary script via Pydantic AI agent
    4. Save script to markdown
    5. Generate audio via ElevenLabs v3 (unless script_only=True)
    """
    pipeline_t0 = time.monotonic()
    output_path = Path(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if script_only and with_video:
        raise ValueError("Cannot generate video when --script-only is enabled")

    total_steps = 4 if script_only else (6 if with_video else 5)

    # --- Step 1: Parse RSS feeds ---
    log.info("=" * 60)
    log.info("[Step 1/%d] Fetching RSS feeds", total_steps)
    log.info("=" * 60)
    feed_urls = [
        line.strip()
        for line in Path(sources_file).read_text().strip().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    log.info("Found %d feed URLs in %s", len(feed_urls), sources_file)

    episodes = await fetch_all_episodes(feed_urls)
    if not episodes:
        raise RuntimeError("No episodes could be fetched from the provided feeds.")

    # --- Step 2: Transcribe ---
    log.info("")
    log.info("=" * 60)
    log.info("[Step 2/%d] Transcribing episodes via AssemblyAI", total_steps)
    log.info("=" * 60)
    transcribed = await transcribe_all(episodes)
    if not transcribed:
        raise RuntimeError("No episodes could be transcribed.")

    # --- Step 3: Summarize ---
    log.info("")
    log.info("=" * 60)
    log.info("[Step 3/%d] Generating mergecast script via LLM", total_steps)
    log.info("=" * 60)
    generation_date = datetime.now().strftime("%B %d, %Y")
    script = await generate_script(transcribed, target_minutes, generation_date)

    # --- Step 4: Save script ---
    log.info("")
    log.info("=" * 60)
    log.info("[Step 4/%d] Saving script", total_steps)
    log.info("=" * 60)
    script_path = _save_script(script, output_path, timestamp)
    log.info("Script saved to: %s", script_path)

    # --- Step 5: Generate audio ---
    audio_path_str: str | None = None
    video_path_str: str | None = None
    if not script_only:
        log.info("")
        log.info("=" * 60)
        log.info("[Step 5/%d] Generating audio via ElevenLabs", total_steps)
        log.info("=" * 60)
        audio_file = output_path / f"mergecast_{timestamp}.mp3"
        await generate_audio(
            script.full_text,
            audio_file,
            tts_concurrency=tts_concurrency,
        )
        audio_path_str = str(audio_file)

        if with_video:
            log.info("")
            log.info("=" * 60)
            log.info("[Step 6/%d] Generating YouTube video", total_steps)
            log.info("=" * 60)
            video_file = output_path / f"mergecast_{timestamp}.mp4"
            generate_video(
                audio_path=audio_file,
                background_path=video_background,
                output_path=video_file,
                title=video_title,
                generation_date=generation_date,
            )
            video_path_str = str(video_file)
    else:
        log.info("Skipping audio generation (--script-only)")

    pipeline_elapsed = time.monotonic() - pipeline_t0

    result = MergecastResult(
        script=script,
        script_path=str(script_path),
        audio_path=audio_path_str,
        video_path=video_path_str,
        sources=[ep.metadata for ep in transcribed],
        target_minutes=target_minutes,
    )

    log.info("")
    log.info("=" * 60)
    log.info("MERGECAST COMPLETE (total time: %.0fs)", pipeline_elapsed)
    log.info("=" * 60)
    log.info("  Script:       %s", result.script_path)
    if result.audio_path:
        log.info("  Audio:        %s", result.audio_path)
    if result.video_path:
        log.info("  Video:        %s", result.video_path)
    log.info("  Sources:      %d episodes", len(result.sources))
    log.info(
        "  Script length: %d words (target: %d words / %d min)",
        script.word_count,
        target_minutes * 150,
        target_minutes,
    )

    return result
