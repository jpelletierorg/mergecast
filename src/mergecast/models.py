"""Core data models for the mergecast pipeline."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class EpisodeMetadata(BaseModel):
    """Metadata extracted from an RSS feed entry for a single podcast episode."""

    podcast_title: str = Field(description="Title of the podcast show")
    episode_title: str = Field(description="Title of the specific episode")
    author: str = Field(default="Unknown", description="Author or host of the podcast")
    published_date: str = Field(
        default="Unknown", description="Publication date of the episode"
    )
    description: str = Field(
        default="", description="Episode description or summary from the feed"
    )
    audio_url: str = Field(description="Direct URL to the episode audio file")
    episode_guid: str = Field(
        description="Unique identifier for the episode from the RSS feed"
    )
    feed_url: str = Field(description="The RSS feed URL this episode came from")


class TranscribedEpisode(BaseModel):
    """An episode with its transcript attached."""

    metadata: EpisodeMetadata
    transcript: str = Field(description="Full text transcript of the episode")


class MergecastSection(BaseModel):
    """A single section within the mergecast body."""

    heading: str = Field(description="Section heading describing the theme")
    content: str = Field(
        description="The analytical content of this section, written for narration"
    )


class MergecastScript(BaseModel):
    """The structured output of the summarizer agent.

    This is the full script that will be narrated via TTS.
    """

    introduction: str = Field(
        description=(
            "Opening segment that names every source podcast (title and author), "
            "sets the context, and previews the key themes covered in this mergecast."
        )
    )
    sections: list[MergecastSection] = Field(
        description=(
            "Thematic body sections. Each section covers a coherent topic drawn "
            "from one or more source episodes, with analytical depth and context."
        )
    )
    conclusion: str = Field(
        description=(
            "Closing segment that synthesizes the key takeaways, highlights "
            "actionable insights, and ties the themes together."
        )
    )

    @property
    def full_text(self) -> str:
        """Render the complete script as a single string for TTS."""
        parts = [self.introduction]
        for section in self.sections:
            parts.append(f"\n\n{section.heading}\n\n{section.content}")
        parts.append(f"\n\n{self.conclusion}")
        return "\n\n".join(parts)

    @property
    def word_count(self) -> int:
        """Approximate word count of the full script."""
        return len(self.full_text.split())


class MergecastResult(BaseModel):
    """Final output of the mergecast pipeline."""

    script: MergecastScript
    script_path: str = Field(description="Path to the saved script markdown file")
    audio_path: str | None = Field(
        default=None, description="Path to the generated audio file, if produced"
    )
    video_path: str | None = Field(
        default=None, description="Path to the generated video file, if produced"
    )
    sources: list[EpisodeMetadata] = Field(
        description="Metadata for all source episodes that went into this mergecast"
    )
    generated_at: datetime = Field(default_factory=datetime.now)
    target_minutes: int
