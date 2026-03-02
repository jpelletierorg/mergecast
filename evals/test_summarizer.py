"""Evals for the mergecast summarizer agent.

Uses pydantic-evals with LLMJudge to evaluate the quality of generated
mergecast scripts against specific rubrics.

Run with: uv run python -m evals.test_summarizer
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from pydantic_ai.settings import ModelSettings
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext, LLMJudge

from mergecast.models import MergecastScript

# ---------------------------------------------------------------------------
# Custom evaluator: target word count within tolerance
# ---------------------------------------------------------------------------

WORDS_PER_MINUTE = 150


@dataclass
class TargetWordCount(Evaluator[str, MergecastScript]):
    """Check that the script word count is within tolerance of the target."""

    target_minutes: int = 45
    tolerance: float = 0.15  # 15% tolerance

    def evaluate(self, ctx: EvaluatorContext[str, MergecastScript]) -> float:
        if ctx.output is None:
            return 0.0
        target_words = self.target_minutes * WORDS_PER_MINUTE
        actual_words = ctx.output.word_count
        deviation = abs(actual_words - target_words) / target_words
        if deviation <= self.tolerance:
            return 1.0
        elif deviation <= self.tolerance * 2:
            return 0.5
        return 0.0


# ---------------------------------------------------------------------------
# Build eval dataset for a given script
# ---------------------------------------------------------------------------


def build_eval_dataset(
    script: MergecastScript,
    source_descriptions: str,
    target_minutes: int,
) -> Dataset[str, MergecastScript, None]:
    """Build a pydantic-evals Dataset that evaluates a mergecast script.

    The 'task' function will simply return the already-generated script.
    The input is the source descriptions string (for context in LLMJudge).
    """
    judge_model = "openrouter:google/gemini-2.5-flash"

    judge_settings = ModelSettings(temperature=0.0)

    return Dataset[str, MergecastScript, None](
        cases=[
            Case(
                name="mergecast_quality",
                inputs=source_descriptions,
                expected_output=script,
            ),
        ],
        evaluators=[
            # 1. Source attribution: all podcasts enumerated in introduction
            LLMJudge(
                rubric=(
                    "The introduction enumerates every source podcast as a "
                    "distinct spoken list item. For each podcast, the name, "
                    "episode title, and host are explicitly stated. The list "
                    "is structured as a clear enumeration, not buried inside "
                    "analytical prose or thematic discussion."
                ),
                include_input=True,
                model=judge_model,
                model_settings=judge_settings,
                assertion={
                    "evaluation_name": "source_attribution",
                    "include_reason": True,
                },
            ),
            # 2. Intro brevity: introduction is terse and functional
            LLMJudge(
                rubric=(
                    "The introduction is concise and purely functional. It "
                    "contains ONLY: (1) a single sentence defining what a "
                    "mergecast is, (2) the generation date, (3) the enumerated "
                    "list of source podcasts, and (4) a brief transition "
                    "sentence. It does NOT contain thematic previews, content "
                    "analysis, section outlines, editorial commentary, or any "
                    "analytical discussion of the podcast material."
                ),
                model=judge_model,
                model_settings=judge_settings,
                assertion={
                    "evaluation_name": "intro_brevity",
                    "include_reason": True,
                },
            ),
            # 3. Intro mergecast definition
            LLMJudge(
                rubric=(
                    "The very first sentence of the output explains that this "
                    "is a mergecast, an AI-generated summary that extracts "
                    "essential ideas from podcasts. This definition is exactly "
                    "one or two sentences, no more."
                ),
                model=judge_model,
                model_settings=judge_settings,
                assertion={
                    "evaluation_name": "intro_mergecast_definition",
                    "include_reason": True,
                },
            ),
            # 4. Structure compliance
            LLMJudge(
                rubric=(
                    "The output follows a clear three-part structure: "
                    "(1) an introduction that sets context, "
                    "(2) multiple thematic body sections each with a heading, and "
                    "(3) a conclusion that synthesizes takeaways. "
                    "The structure must be present and clearly delineated."
                ),
                model=judge_model,
                model_settings=judge_settings,
                assertion={
                    "evaluation_name": "structure_compliance",
                    "include_reason": True,
                },
            ),
            # 3. Actionable insights
            LLMJudge(
                rubric=(
                    "The summary extracts concrete, actionable insights rather than "
                    "vague generalities. Specific claims, data points, recommendations, "
                    "or frameworks should be present. The content should make the listener "
                    "feel they learned something specific and useful."
                ),
                include_input=True,
                model=judge_model,
                model_settings=judge_settings,
                score={
                    "evaluation_name": "actionable_insights",
                    "include_reason": True,
                },
                assertion=False,
            ),
            # 4. No fluff
            LLMJudge(
                rubric=(
                    "The summary omits filler content, small talk, advertisements, "
                    "sponsor reads, tangential anecdotes, and other low-value content "
                    "from the source material. Every paragraph should deliver substantive "
                    "information or analysis."
                ),
                model=judge_model,
                model_settings=judge_settings,
                assertion={"evaluation_name": "no_fluff", "include_reason": True},
            ),
            # 5. Context enrichment
            LLMJudge(
                rubric=(
                    "When the summary references technical concepts, research findings, "
                    "or domain-specific terms that a general educated listener might not "
                    "know, it provides sufficient context or brief explanation to make "
                    "the content accessible. The listener should not feel lost."
                ),
                model=judge_model,
                model_settings=judge_settings,
                score={"evaluation_name": "context_enrichment", "include_reason": True},
                assertion=False,
            ),
            # 6. Target length
            TargetWordCount(target_minutes=target_minutes),
            # 7. No artificial links between episodes
            LLMJudge(
                rubric=(
                    "The body sections do NOT manufacture artificial thematic "
                    "connections, analogies, or parallels between unrelated "
                    "podcast episodes. Each body section covers one podcast "
                    "episode independently, like a news segment in a bulletin. "
                    "Cross-references between episodes are only present when "
                    "two episodes genuinely discuss the same specific topic. "
                    "The conclusion also does not force grand narratives that "
                    "tie unrelated episodes together."
                ),
                model=judge_model,
                model_settings=judge_settings,
                assertion={
                    "evaluation_name": "no_artificial_links",
                    "include_reason": True,
                },
            ),
            # 8. Guest credentials
            LLMJudge(
                rubric=(
                    "For each body section that covers a podcast with a guest, "
                    "evaluate whether the guest is appropriately introduced. "
                    "If the INPUT transcript contains information about who the "
                    "guest is (their credentials, professional role, background, "
                    "or expertise), then the corresponding body section in the "
                    "OUTPUT should include a brief description establishing who "
                    "the guest is and why their perspective is authoritative. "
                    "If the transcript does NOT contain guest credentials "
                    "(because the guest is extremely famous and needs no "
                    "introduction, or because it is a solo episode), then the "
                    "absence of credentials in the output is acceptable. "
                    "Credentials mentioned in the output must NOT be fabricated "
                    "- they must be grounded in what the transcript actually "
                    "contains."
                ),
                include_input=True,
                model=judge_model,
                model_settings=judge_settings,
                assertion={
                    "evaluation_name": "guest_credentials",
                    "include_reason": True,
                },
            ),
            # 9. No editorializing
            LLMJudge(
                rubric=(
                    "The output does NOT contain editorial superlatives or "
                    "value judgments about the quality of the podcasts or "
                    "conversations themselves. Phrases like 'in a gripping "
                    "session,' 'a brilliant conversation,' 'a fascinating "
                    "discussion,' 'a landmark episode,' 'a riveting exchange,' "
                    "'an extraordinary interview,' or similar qualitative "
                    "descriptions of the conversation must be ABSENT. The "
                    "script should report what was said without commenting "
                    "on how impressive or exciting the discussion was. "
                    "Simple neutral framing like 'X discusses,' 'X explains,' "
                    "or 'X argues' is correct."
                ),
                model=judge_model,
                model_settings=judge_settings,
                assertion={
                    "evaluation_name": "no_editorializing",
                    "include_reason": True,
                },
            ),
            # 10. No meta-commentary in conclusion
            LLMJudge(
                rubric=(
                    "Examine ONLY the conclusion section of the output (the "
                    "final section after all body sections). The conclusion "
                    "must NOT begin with any self-referential or meta-commentary "
                    "sentence. Specifically, it must NOT open with phrases like "
                    "'To conclude this mergecast,' 'As we synthesize the "
                    "insights,' 'In this briefing we covered,' 'Here are the "
                    "key takeaways,' 'Let us now recap,' or any similar "
                    "framing that describes what the conclusion is about to do. "
                    "Instead, the conclusion must begin IMMEDIATELY with a "
                    "substantive takeaway — typically starting with the name "
                    "of a podcast, guest, or a direct insight. The principle "
                    "is 'demonstrate, do not explicate.'"
                ),
                model=judge_model,
                model_settings=judge_settings,
                assertion={
                    "evaluation_name": "no_meta_commentary",
                    "include_reason": True,
                },
            ),
            # 11. Academic tone
            LLMJudge(
                rubric=(
                    "The narration uses a formal, analytical tone appropriate for an "
                    "academic or professional briefing. It avoids casual podcast-style "
                    "banter, exclamations like 'wow' or 'amazing', colloquialisms, and "
                    "overly informal language. The tone should be authoritative and "
                    "measured."
                ),
                model=judge_model,
                model_settings=judge_settings,
                assertion={"evaluation_name": "academic_tone", "include_reason": True},
            ),
        ],
    )


def run_evals(
    script: MergecastScript,
    source_descriptions: str,
    target_minutes: int,
) -> None:
    """Run the eval suite against a generated mergecast script and print results."""

    dataset = build_eval_dataset(script, source_descriptions, target_minutes)

    # The task function just returns the pre-generated script
    async def return_script(inputs: str) -> MergecastScript:
        return script

    report = dataset.evaluate_sync(return_script)
    report.print(
        include_input=False,
        include_output=False,
        include_reasons=True,
    )


# ---------------------------------------------------------------------------
# CLI entry point for running evals on a saved script
# ---------------------------------------------------------------------------


def main() -> None:
    """Run evals on a previously generated mergecast script.

    Usage: uv run python -m evals.test_summarizer <script.md> [target_minutes]
    """
    load_dotenv()

    if len(sys.argv) < 2:
        print("Usage: uv run python -m evals.test_summarizer <output_dir>")
        print("  Looks for the most recent mergecast_*.md in the output directory.")
        sys.exit(1)

    output_dir = Path(sys.argv[1])
    target_minutes = int(sys.argv[2]) if len(sys.argv) > 2 else 45

    # Find the most recent script
    scripts = sorted(output_dir.glob("mergecast_*.md"), reverse=True)
    if not scripts:
        print(f"No mergecast scripts found in {output_dir}")
        sys.exit(1)

    script_path = scripts[0]
    print(f"Running evals on: {script_path}")

    # Parse the markdown back into a MergecastScript
    # This is a simplified parser - the script was saved in a known format
    text = script_path.read_text()
    sections_raw = text.split("\n## ")

    intro = ""
    body_sections = []
    conclusion = ""

    for part in sections_raw:
        if part.startswith("Introduction\n"):
            intro = part.replace("Introduction\n", "").strip()
        elif part.startswith("Conclusion\n"):
            conclusion = part.replace("Conclusion\n", "").strip()
        elif not part.startswith("# Mergecast"):
            lines = part.strip().split("\n", 1)
            heading = lines[0].strip()
            content = lines[1].strip() if len(lines) > 1 else ""
            if heading and content:
                body_sections.append({"heading": heading, "content": content})

    from mergecast.models import MergecastSection

    script = MergecastScript(
        introduction=intro,
        sections=[MergecastSection(**s) for s in body_sections],
        conclusion=conclusion,
    )

    # Build source descriptions from the introduction (best we can do without metadata)
    source_descriptions = (
        f"Source podcasts mentioned in the script introduction:\n{intro}"
    )

    print(f"Script word count: {script.word_count}")
    print(
        f"Target: {target_minutes} minutes ({target_minutes * WORDS_PER_MINUTE} words)"
    )
    print()

    run_evals(script, source_descriptions, target_minutes)


if __name__ == "__main__":
    main()
