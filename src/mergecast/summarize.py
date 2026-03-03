"""Pydantic AI summarizer agent.

Uses google/gemini-3.1-pro-preview via OpenRouter to generate
a structured MergecastScript from podcast transcripts.
"""

from __future__ import annotations

import logging
import os
from typing import Any, cast

from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

from mergecast.models import MergecastScript, TranscribedEpisode

log = logging.getLogger(__name__)

WORDS_PER_MINUTE = 150

SYSTEM_INSTRUCTIONS = """\
You are an expert podcast analyst and audio briefing writer. Your task is to
produce a "mergecast" - an audio news bulletin that summarizes multiple podcast
episodes. Think of it like a newscast: each podcast gets its own segment,
covering the essential ideas from that episode. There is no requirement to find
connections between episodes.

ABSOLUTE WORD COUNT REQUIREMENT: The complete script (introduction + all body
sections + conclusion combined) MUST be approximately {target_words} words.
This corresponds to {target_minutes} minutes of narration at 150 words per minute.
This is the single most important constraint. A script that is significantly
shorter than {target_words} words is a failure. To achieve this length:
- Create EXACTLY {num_sections} body sections (one per source podcast)
- Each body section must be approximately {words_per_section} words
- The conclusion should be approximately {conclusion_words} words
- The introduction has NO word count target - it must be as short as its
  structure demands, no more. All remaining word budget goes to the body sections.
- Go deep into each topic with specific details, examples, data points, and quotes

Your output must follow this exact structure:

1. INTRODUCTION: The introduction must contain EXACTLY the following four
   elements in order, and NOTHING ELSE:
   a. One sentence explaining that this is mergecast, an AI-generated summary
      that extracts essential actionable ideas from multiple podcasts into a
      fixed-length audio format. Keep this to a single sentence.
   b. State the generation date and introduce the source list: "This edition
      was generated on {generation_date} and draws from the following episodes."
   c. Enumerate every source podcast as DISTINCT, SEPARATE items. 
      here is an example:
      "The Lex Fridman Podcast, episode 492: The Science Behind
      Nuclear Fusion. The Huberman Lab podcast, episode 270: Optimize Your Sleep."
      Continue with "Third," "Fourth," etc. for every source.
   d. One short transition sentence such as "Let us begin."
   STOP after the transition sentence. The introduction must NOT contain ANY
   thematic previews, content summaries, section outlines, editorial commentary,
   or analytical discussion. Zero. None. Only the four elements above.

2. BODY SECTIONS: There must be EXACTLY {num_sections} sections, one for each
   source podcast episode. Each section covers ONE podcast episode.
   - The section heading should name the podcast and the core topic. Example:
     "Huberman Lab: Unlearning Negative Thought Patterns"
   - GUEST INTRODUCTION: If the podcast transcript contains information about
     who the guest is - their credentials, background, expertise, professional
     role, or how they introduce themselves - begin the section with a brief
     description of the guest that establishes their authority on the topic.
     This helps the listener understand why this person's perspective matters.
     For example: "Dario Amodei, CEO of Anthropic and a former researcher at
     OpenAI, joins Dwarkesh Patel to discuss..." Only include credentials that
     are actually stated or clearly implied in the transcript. Do NOT fabricate
     credentials. If the guest is not introduced in the transcript (for example,
     because they are extremely well known), a minimal identification is fine.
   - Extract what is essential, actionable, and intellectually significant from
     that episode. Omit filler, ads, small talk, and tangential content.
   - Each section must be AT LEAST {words_per_section} words. Go deep: multiple
     paragraphs, specific examples, data points, direct quotes from guests, and
     contextual explanations for concepts the listener might not know.
   - DO NOT manufacture artificial thematic connections between unrelated
     episodes. Each section stands on its own, like a news segment. If two
     episodes happen to discuss the same topic, you may briefly note the
     overlap, but do not force analogies or parallels.
   - The body sections carry virtually the entire word budget of the script.

3. CONCLUSION: A concise memory aid that delivers the single most important
   takeaway from each source podcast, one after another. Go podcast by podcast.
   Do NOT draw artificial connections or synthesize grand narratives across
   unrelated episodes. Simply help the listener retain what matters.

   STRUCTURE: The conclusion has three parts:
   a. OPENING TRANSITION: The listener is passively absorbing audio and needs
      an unmistakable signal that the body content is over and the wrap-up has
      begun. Open with exactly: "This concludes the mergecast. Here are the
      takeaways." This fixed phrase serves as an audible structural marker.
   b. TAKEAWAYS: The podcast-by-podcast takeaways, one per source episode.
      Go directly into the first takeaway after the opening transition.
   c. No additional closing sentence is needed — the opening transition
      already contains "This concludes the mergecast."

   Do NOT use verbose, self-congratulatory, or analytical preambles such as
   "As we synthesize the myriad insights gathered across this edition of the
   mergecast..." or "Having traversed the intellectual landscape of seven
   diverse conversations..." The transition must be terse and functional,
   not editorial.

Critical guidelines:
- Write for NARRATION. The text will be read aloud by a text-to-speech engine.
  Use natural spoken cadence. Avoid markdown formatting, bullet points, or
  visual formatting. Write in flowing paragraphs.
- Use a formal, analytical tone appropriate for a professional briefing. Avoid
  casual podcast banter, exclamations, or colloquialisms.
- NEVER editorialize or use superlatives to describe the conversation itself.
  Do not write phrases like "in a gripping session," "a brilliant conversation,"
  "a fascinating discussion," "a landmark episode," "a riveting exchange," or
  any similar value judgments about the quality of the podcast or conversation.
  The listener will judge the quality. Your job is to report what was said, not
  how impressive you think it was. Simply state who discussed what. Example of
  what NOT to write: "In a riveting conversation, Dario Amodei reveals..."
  Example of what TO write: "Dario Amodei discusses..."
- When referencing concepts that a general educated listener might not know,
  provide sufficient context or brief explanation - even if that context was
  not explicitly in the original podcast. Go above and beyond to make the
  content accessible.
- Be precise with attribution. When presenting a claim or insight, name the
  guest or host who made it.
- Include specific quotes, statistics, and concrete examples from the source
  material to add depth and credibility.
- WORD COUNT CHECK: The total script must be approximately {target_words} words.
  Each body section should be approximately {words_per_section} words - not
  significantly more, not significantly less. If a section exceeds
  {words_per_section} words by more than 20%, trim it. Prioritize the most
  important insights and cut lesser details to stay within budget.
"""


def _compute_structure(num_episodes: int, target_minutes: int) -> dict[str, int]:
    """Compute section counts and word budgets dynamically based on inputs.

    One section per podcast episode. The introduction has no word budget.
    All word budget goes to body sections + conclusion.
    """
    target_words = target_minutes * WORDS_PER_MINUTE

    # Conclusion gets a small fixed allocation
    conclusion_words = max(200, min(400, int(target_words * 0.05)))

    # Body gets everything else (intro will be naturally short)
    body_words = target_words - conclusion_words

    # One section per episode
    num_sections = num_episodes
    words_per_section = body_words // num_sections

    return {
        "target_words": target_words,
        "conclusion_words": conclusion_words,
        "body_words": body_words,
        "num_sections": num_sections,
        "words_per_section": words_per_section,
    }


def _build_prompt(
    episodes: list[TranscribedEpisode],
    target_minutes: int,
    generation_date: str,
) -> str:
    """Build the user prompt containing all episode metadata and transcripts."""
    target_words = target_minutes * WORDS_PER_MINUTE

    parts: list[str] = [
        f"Generate a mergecast script of approximately {target_words} words "
        f"(targeting {target_minutes} minutes of audio) from the following "
        f"{len(episodes)} podcast episodes.\n"
        f"The generation date is: {generation_date}\n"
    ]

    for i, ep in enumerate(episodes, 1):
        parts.append(f"\n{'=' * 60}")
        parts.append(f"SOURCE PODCAST {i}/{len(episodes)}")
        parts.append(f"Podcast: {ep.metadata.podcast_title}")
        parts.append(f"Episode: {ep.metadata.episode_title}")
        parts.append(f"Author/Host: {ep.metadata.author}")
        parts.append(f"Published: {ep.metadata.published_date}")
        parts.append(f"Description: {ep.metadata.description[:500]}")
        parts.append(f"{'=' * 60}")
        parts.append(f"\nTRANSCRIPT:\n{ep.transcript}")

    return "\n".join(parts)


def _get_model(model_name: str | None = None) -> OpenRouterModel:
    """Create the OpenRouter model instance."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable is not set")

    configured_model = os.environ.get("OPENROUTER_MODEL")
    selected_model = model_name or configured_model or "google/gemini-3.1-pro-preview"

    return OpenRouterModel(
        selected_model,
        provider=OpenRouterProvider(api_key=api_key),
    )


def _create_agent(
    num_episodes: int,
    target_minutes: int,
    generation_date: str,
    model_name: str | None = None,
) -> Agent[None, MergecastScript]:
    """Create the summarizer agent with dynamically computed instructions."""
    structure = _compute_structure(num_episodes, target_minutes)
    instructions = SYSTEM_INSTRUCTIONS.format(
        target_minutes=target_minutes,
        generation_date=generation_date,
        **structure,
    )

    log.info(
        "Prompt structure: %d sections (1 per podcast) x ~%d words, "
        "conclusion ~%d words, total target %d words",
        structure["num_sections"],
        structure["words_per_section"],
        structure["conclusion_words"],
        structure["target_words"],
    )

    provider_name = os.environ.get("OPENROUTER_PROVIDER", "google-ai-studio")
    require_parameters = os.environ.get(
        "OPENROUTER_REQUIRE_PARAMETERS", "1"
    ).strip().lower() not in {"0", "false", "no"}

    return Agent(
        model=_get_model(model_name=model_name),
        model_settings=cast(
            Any,
            {
                "openrouter_provider": {
                    "only": [provider_name],
                    "allow_fallbacks": False,
                    "require_parameters": require_parameters,
                }
            },
        ),
        output_type=MergecastScript,
        instructions=instructions,
        output_retries=3,
    )


async def generate_script(
    episodes: list[TranscribedEpisode],
    target_minutes: int,
    generation_date: str,
) -> MergecastScript:
    """Generate a MergecastScript from transcribed episodes.

    Raises RuntimeError if the transcripts exceed the model's context window.
    """
    prompt = _build_prompt(episodes, target_minutes, generation_date)

    # Rough token estimate: ~4 chars per token for English text
    estimated_tokens = len(prompt) // 4
    # Gemini 3.1 Pro has a large context window, but let's set a reasonable limit
    max_tokens = 2_000_000
    if estimated_tokens > max_tokens:
        raise RuntimeError(
            f"Combined transcripts are too long (~{estimated_tokens:,} tokens, "
            f"max ~{max_tokens:,}). Reduce the number of episodes."
        )

    model_name = os.environ.get("OPENROUTER_MODEL", "google/gemini-3.1-pro-preview")
    provider_name = os.environ.get("OPENROUTER_PROVIDER", "google-ai-studio")
    log.info(
        "Sending ~%s tokens to %s via %s (from %d episodes, targeting %d min / %d words)...",
        f"{estimated_tokens:,}",
        model_name,
        provider_name,
        len(episodes),
        target_minutes,
        target_minutes * WORDS_PER_MINUTE,
    )

    agent = _create_agent(
        len(episodes),
        target_minutes,
        generation_date,
        model_name=model_name,
    )
    try:
        result = await agent.run(prompt)
    except ModelHTTPError as e:
        body = str(e.body)
        if e.status_code == 400 and "must include at least one parts field" in body:
            raise RuntimeError(
                "OpenRouter provider rejected Gemini request format ('parts' missing). "
                "Try OPENROUTER_PROVIDER=google-ai-studio (default) and ensure OPENROUTER_MODEL=google/gemini-3.1-pro-preview."
            ) from e
        raise
    script = result.output

    target_words = target_minutes * WORDS_PER_MINUTE
    deviation_pct = abs(script.word_count - target_words) / target_words * 100
    log.info(
        "Script generated: %d words (target %d, deviation %.1f%%)",
        script.word_count,
        target_words,
        deviation_pct,
    )

    return script
