"""Caching layer for mergecast pipeline operations.

Caches RSS feeds (with TTL) and transcripts (permanent, keyed by episode GUID).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

CACHE_DIR = Path(".mergecast/cache")
FEEDS_DIR = CACHE_DIR / "feeds"
TRANSCRIPTS_DIR = CACHE_DIR / "transcripts"

# Default feed cache TTL: 1 hour
FEED_TTL_SECONDS = 3600


def _ensure_dirs() -> None:
    """Create cache directories if they don't exist."""
    FEEDS_DIR.mkdir(parents=True, exist_ok=True)
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)


def _hash_key(key: str) -> str:
    """Create a filesystem-safe hash from a string key."""
    return hashlib.sha256(key.encode()).hexdigest()[:32]


# --- Feed cache ---


def get_cached_feed(feed_url: str) -> str | None:
    """Return cached feed XML if it exists and hasn't expired."""
    _ensure_dirs()
    cache_file = FEEDS_DIR / f"{_hash_key(feed_url)}.xml"
    meta_file = FEEDS_DIR / f"{_hash_key(feed_url)}.meta"

    if not cache_file.exists() or not meta_file.exists():
        return None

    meta = json.loads(meta_file.read_text())
    cached_at = meta.get("cached_at", 0)
    if time.time() - cached_at > FEED_TTL_SECONDS:
        return None

    return cache_file.read_text()


def save_feed_cache(feed_url: str, content: str) -> None:
    """Save feed XML to cache with timestamp."""
    _ensure_dirs()
    cache_file = FEEDS_DIR / f"{_hash_key(feed_url)}.xml"
    meta_file = FEEDS_DIR / f"{_hash_key(feed_url)}.meta"

    cache_file.write_text(content)
    meta_file.write_text(json.dumps({"feed_url": feed_url, "cached_at": time.time()}))


# --- Transcript cache ---


def get_cached_transcript(episode_guid: str) -> str | None:
    """Return cached transcript text if it exists. Transcripts never expire."""
    _ensure_dirs()
    cache_file = TRANSCRIPTS_DIR / f"{_hash_key(episode_guid)}.txt"
    if cache_file.exists():
        return cache_file.read_text()
    return None


def save_transcript_cache(episode_guid: str, transcript: str) -> None:
    """Save transcript text to cache. Permanent storage keyed by episode GUID."""
    _ensure_dirs()
    cache_file = TRANSCRIPTS_DIR / f"{_hash_key(episode_guid)}.txt"
    cache_file.write_text(transcript)
