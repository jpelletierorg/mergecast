"""Strict metadata templates for YouTube publishing."""

from __future__ import annotations

from datetime import datetime

from mergecast.models import EpisodeMetadata

DEFAULT_TAGS = [
    "mergecast",
    "podcast summary",
    "podcast digest",
    "ai generated briefing",
    "long form audio",
]


def build_title(generation_date: datetime | None = None) -> str:
    """Build a strict title template for YouTube uploads."""
    generation_date = generation_date or datetime.now()
    return f"Mergecast | {generation_date.strftime('%B %d, %Y')}"


def build_description(
    sources: list[EpisodeMetadata],
    target_minutes: int,
    generation_date: datetime | None = None,
) -> str:
    """Build a strict YouTube description template."""
    generation_date = generation_date or datetime.now()
    _ = sources
    return "\n".join(
        [
            f"Mergecast for {generation_date.strftime('%B %d, %Y')}.",
            (
                "This is an AI-generated fixed-length audio briefing that condenses "
                "the latest episodes from multiple podcasts."
            ),
            f"Target runtime: {target_minutes} minutes.",
        ]
    )
