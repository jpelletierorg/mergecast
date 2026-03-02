"""AssemblyAI transcription: submit audio URLs and retrieve transcripts.

Audio URLs are passed directly to AssemblyAI - they download the audio
server-side, which is faster than downloading locally then uploading.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

import assemblyai as aai

from mergecast.cache import get_cached_transcript, save_transcript_cache
from mergecast.models import EpisodeMetadata, TranscribedEpisode

log = logging.getLogger(__name__)


def _configure_assemblyai() -> None:
    """Configure AssemblyAI with API key from environment."""
    api_key = os.environ.get("ASSEMBLYAI_API_KEY")
    if not api_key:
        raise RuntimeError("ASSEMBLYAI_API_KEY environment variable is not set")
    aai.settings.api_key = api_key


async def transcribe_episode(episode: EpisodeMetadata) -> TranscribedEpisode:
    """Transcribe a single episode. Uses cache if available."""
    short_name = f"{episode.podcast_title}: {episode.episode_title[:60]}"

    # Check cache first
    cached = get_cached_transcript(episode.episode_guid)
    if cached is not None:
        log.info("  [cached] %s (%s chars)", short_name, f"{len(cached):,}")
        return TranscribedEpisode(metadata=episode, transcript=cached)

    log.info("  [submitting] %s", short_name)
    t0 = time.monotonic()

    _configure_assemblyai()

    config = aai.TranscriptionConfig(
        speech_models=["universal-3-pro", "universal-2"],
        speaker_labels=True,
    )

    # Run the synchronous AssemblyAI SDK call in a thread pool
    # so we don't block the event loop
    transcriber = aai.Transcriber()
    transcript = await asyncio.to_thread(
        transcriber.transcribe, episode.audio_url, config=config
    )

    if transcript.status == aai.TranscriptStatus.error:
        raise RuntimeError(
            f"Transcription failed for {episode.episode_title}: {transcript.error}"
        )

    text = transcript.text or ""

    # Cache the result
    save_transcript_cache(episode.episode_guid, text)

    elapsed = time.monotonic() - t0
    log.info(
        "  [transcribed] %s (%s chars, %.0fs)",
        short_name,
        f"{len(text):,}",
        elapsed,
    )
    return TranscribedEpisode(metadata=episode, transcript=text)


async def transcribe_all(
    episodes: list[EpisodeMetadata],
) -> list[TranscribedEpisode]:
    """Transcribe all episodes concurrently."""
    t0 = time.monotonic()
    log.info("Starting transcription of %d episodes concurrently...", len(episodes))

    results = await asyncio.gather(
        *[transcribe_episode(ep) for ep in episodes],
        return_exceptions=True,
    )

    transcribed: list[TranscribedEpisode] = []
    for episode, result in zip(episodes, results):
        if isinstance(result, BaseException):
            log.error(
                'Failed to transcribe "%s": %s',
                episode.episode_title,
                result,
            )
            continue
        assert isinstance(result, TranscribedEpisode)
        transcribed.append(result)

    elapsed = time.monotonic() - t0
    total_chars = sum(len(t.transcript) for t in transcribed)
    log.info(
        "Transcription complete: %d/%d episodes, %s total chars in %.0fs",
        len(transcribed),
        len(episodes),
        f"{total_chars:,}",
        elapsed,
    )
    return transcribed
