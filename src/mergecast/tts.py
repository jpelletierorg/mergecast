"""ElevenLabs TTS: convert script text to audio using Eleven v3.

Handles chunking (v3 has a 5,000 char limit per request) and supports
bounded concurrency for faster generation.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import re
import time
from pathlib import Path

from elevenlabs import ElevenLabs
from pydub import AudioSegment  # type: ignore[import-untyped]

log = logging.getLogger(__name__)

MAX_CHARS_PER_CHUNK = 4500  # Stay under 5000 limit with some margin


def _get_client() -> ElevenLabs:
    """Create ElevenLabs client."""
    api_key = os.environ.get("ELEVENLABS_API_KEY")
    if not api_key:
        raise RuntimeError("ELEVENLABS_API_KEY environment variable is not set")
    return ElevenLabs(api_key=api_key)


def _get_voice_id() -> str:
    """Get the configured voice ID."""
    voice_id = os.environ.get("ELEVENLABS_VOICE_ID")
    if not voice_id:
        raise RuntimeError("ELEVENLABS_VOICE_ID environment variable is not set")
    return voice_id


def _get_model_id() -> str:
    """Get the configured model ID."""
    return os.environ.get("ELEVENLABS_MODEL_ID", "eleven_v3")


def chunk_text(text: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> list[str]:
    """Split text into chunks at sentence boundaries, respecting max char limit.

    Tries to split at sentence endings (. ! ?) first, then falls back to
    splitting at paragraph or word boundaries.
    """
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    remaining = text

    while remaining:
        if len(remaining) <= max_chars:
            chunks.append(remaining.strip())
            break

        # Find the last sentence boundary within the limit
        search_region = remaining[:max_chars]

        # Try sentence boundaries (. ! ?)  followed by space or newline
        split_pos = -1
        for match in re.finditer(r"[.!?]\s", search_region):
            split_pos = match.end()

        # Fallback: try paragraph boundary
        if split_pos == -1:
            last_para = search_region.rfind("\n\n")
            if last_para > 0:
                split_pos = last_para + 2

        # Fallback: try newline
        if split_pos == -1:
            last_nl = search_region.rfind("\n")
            if last_nl > 0:
                split_pos = last_nl + 1

        # Last resort: split at last space
        if split_pos == -1:
            last_space = search_region.rfind(" ")
            if last_space > 0:
                split_pos = last_space + 1

        # Absolute last resort: hard split
        if split_pos == -1:
            split_pos = max_chars

        chunk = remaining[:split_pos].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_pos:]

    return chunks


def _generate_chunk_audio(
    voice_id: str,
    model_id: str,
    text: str,
) -> tuple[bytes, str | None]:
    """Generate audio for a single text chunk. Returns (audio_bytes, request_id)."""
    client = _get_client()
    kwargs: dict = {
        "voice_id": voice_id,
        "text": text,
        "model_id": model_id,
        "output_format": "mp3_44100_128",
    }

    response = client.text_to_speech.convert(**kwargs)

    # The response is a generator of bytes
    audio_bytes = b"".join(response)

    # ElevenLabs doesn't return request_id in the sync convert response directly.
    return audio_bytes, None


async def generate_audio(
    script_text: str,
    output_path: str | Path,
    tts_concurrency: int = 1,
) -> Path:
    """Generate full audio from script text using ElevenLabs v3.

    Chunks the text, generates audio (optionally concurrently), then
    concatenates all chunks into a single MP3 file.
    """
    t0 = time.monotonic()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    voice_id = _get_voice_id()
    model_id = _get_model_id()

    chunks = chunk_text(script_text)
    total_chars = sum(len(c) for c in chunks)
    log.info(
        "Script split into %d chunks (%s chars total), model=%s, voice=%s",
        len(chunks),
        f"{total_chars:,}",
        model_id,
        voice_id,
    )

    tts_concurrency = max(1, tts_concurrency)

    async def render_chunk(index: int, chunk: str) -> tuple[int, AudioSegment]:
        chunk_t0 = time.monotonic()
        log.info(
            "  [chunk %d/%d] Generating audio for %d chars...",
            index,
            len(chunks),
            len(chunk),
        )

        # Run synchronous ElevenLabs call in thread pool
        audio_bytes, _request_id = await asyncio.to_thread(
            _generate_chunk_audio,
            voice_id,
            model_id,
            chunk,
        )

        segment = AudioSegment.from_mp3(io.BytesIO(audio_bytes))
        chunk_duration = len(segment) / 1000 / 60
        chunk_elapsed = time.monotonic() - chunk_t0
        log.info(
            "  [chunk %d/%d] Done: %.1f min audio generated in %.1fs",
            index,
            len(chunks),
            chunk_duration,
            chunk_elapsed,
        )
        return index, segment

    audio_segments: list[AudioSegment]
    if tts_concurrency == 1 or len(chunks) == 1:
        rendered = [await render_chunk(i, chunk) for i, chunk in enumerate(chunks, 1)]
    else:
        log.info("Generating TTS chunks concurrently (concurrency=%d)", tts_concurrency)
        semaphore = asyncio.Semaphore(tts_concurrency)

        async def render_with_limit(index: int, chunk: str) -> tuple[int, AudioSegment]:
            async with semaphore:
                return await render_chunk(index, chunk)

        rendered = await asyncio.gather(
            *[render_with_limit(i, chunk) for i, chunk in enumerate(chunks, 1)]
        )

    rendered.sort(key=lambda item: item[0])
    audio_segments = [segment for _, segment in rendered]

    # Concatenate all segments
    log.info("Concatenating %d audio segments...", len(audio_segments))
    combined = audio_segments[0]
    for segment in audio_segments[1:]:
        combined += segment

    combined.export(str(output_path), format="mp3", bitrate="128k")
    total_duration = len(combined) / 1000 / 60
    total_elapsed = time.monotonic() - t0

    log.info(
        "Audio generation complete: %s (%.1f min, generated in %.0fs)",
        output_path,
        total_duration,
        total_elapsed,
    )

    return output_path
