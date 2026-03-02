"""RSS feed parsing: fetch feeds and extract latest episode metadata."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import feedparser  # type: ignore[import-untyped]
import httpx

from mergecast.cache import get_cached_feed, save_feed_cache
from mergecast.models import EpisodeMetadata

log = logging.getLogger(__name__)


async def fetch_feed(client: httpx.AsyncClient, feed_url: str) -> str:
    """Fetch RSS feed XML, using cache if available."""
    cached = get_cached_feed(feed_url)
    if cached is not None:
        log.debug("Feed cache hit: %s", feed_url)
        return cached

    t0 = time.monotonic()
    response = await client.get(feed_url, follow_redirects=True)
    response.raise_for_status()
    content = response.text
    save_feed_cache(feed_url, content)
    elapsed = time.monotonic() - t0
    log.debug("Fetched feed in %.1fs: %s (%d bytes)", elapsed, feed_url, len(content))
    return content


def parse_latest_episode(feed_xml: str, feed_url: str) -> EpisodeMetadata:
    """Parse RSS feed XML and extract metadata for the latest episode."""
    parsed: Any = feedparser.parse(feed_xml)

    if not parsed.entries:
        raise ValueError(f"No episodes found in feed: {feed_url}")

    # feedparser usually returns entries in reverse-chronological order,
    # but some feeds don't. Sort by published_parsed if available.
    entries = sorted(
        parsed.entries,
        key=lambda e: e.get("published_parsed") or (0,),
        reverse=True,
    )
    entry = entries[0]

    # Extract audio URL from enclosures
    audio_url = ""
    for link in entry.get("links", []):
        link_type = str(link.get("type", ""))
        if link_type.startswith("audio/") or link.get("rel") == "enclosure":
            audio_url = str(link.get("href", ""))
            break
    if not audio_url:
        for enclosure in entry.get("enclosures", []):
            audio_url = str(enclosure.get("href", ""))
            if audio_url:
                break

    if not audio_url:
        raise ValueError(
            f"No audio enclosure found for latest episode in feed: {feed_url}"
        )

    # Build episode GUID
    episode_guid = str(entry.get("id") or entry.get("guid") or audio_url)

    # Extract published date
    published = str(entry.get("published", "Unknown"))

    # Extract author - try multiple fields
    feed_meta = parsed.feed
    author = str(
        entry.get("author")
        or feed_meta.get("author")
        or entry.get("itunes_author")
        or feed_meta.get("itunes_author")
        or "Unknown"
    )

    return EpisodeMetadata(
        podcast_title=str(feed_meta.get("title", "Unknown Podcast")),
        episode_title=str(entry.get("title", "Unknown Episode")),
        author=author,
        published_date=published,
        description=str(entry.get("summary", "")),
        audio_url=audio_url,
        episode_guid=episode_guid,
        feed_url=feed_url,
    )


async def fetch_all_episodes(feed_urls: list[str]) -> list[EpisodeMetadata]:
    """Fetch all RSS feeds concurrently and extract latest episode from each."""
    t0 = time.monotonic()
    log.info("Fetching %d RSS feeds concurrently...", len(feed_urls))

    async with httpx.AsyncClient(timeout=60.0) as client:
        feed_xmls = await asyncio.gather(
            *[fetch_feed(client, url) for url in feed_urls],
            return_exceptions=True,
        )

    episodes: list[EpisodeMetadata] = []
    for feed_url, result in zip(feed_urls, feed_xmls):
        if isinstance(result, BaseException):
            log.warning("Failed to fetch feed %s: %s", feed_url, result)
            continue
        try:
            episode = parse_latest_episode(result, feed_url)
            episodes.append(episode)
            log.info(
                '  %s - "%s" (%s)',
                episode.podcast_title,
                episode.episode_title,
                episode.published_date,
            )
        except Exception as e:
            log.warning("Failed to parse feed %s: %s", feed_url, e)

    elapsed = time.monotonic() - t0
    log.info(
        "Feed parsing complete: %d/%d episodes retrieved in %.1fs",
        len(episodes),
        len(feed_urls),
        elapsed,
    )
    return episodes
