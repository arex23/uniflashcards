"""Built-in subject prompt presets, user prompt loading, and chunk prompt builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class PromptNotFoundError(FileNotFoundError):
    """Raised when a requested prompt preset cannot be found."""


@dataclass(frozen=True)
class PresetInfo:
    """Metadata describing an available prompt preset."""

    name: str
    source: str  # "built-in" | "customized" | "custom"
    path: Path | None = None


_COMMON_CARD_RULES = """\
Core Rules (follow strictly):
1. Language: Write all flashcard questions and answers in clear, natural prose following the Target Language setting provided at the end of these instructions.
2. Concept Density (NOT 1 card per slide):
   - Extract flashcards by **concept density**, NOT mechanically one card per slide.
   - Emit **0 cards** for title slides, agendas, outlines, section dividers, jokes, administrative announcements, or pure reference lists.
   - Emit **1 synthesized card** when multiple consecutive slides develop a single unified concept, argument, or derivation.
   - Emit **multiple atomic cards** when a single dense slide introduces distinct definitions, mechanisms, formulas, or contrasts.
3. Examples, Exercises & Case Studies:
   - **Redundant or illustrative examples**: When the underlying concept, rule, or technique is already covered elsewhere in the lecture, emit **0 cards** for repetitive worked examples, UI/tool demos, or multi-slide exercise/solution galleries (e.g., consecutive "spot the error/manipulation" slides). At most, synthesize **1 general card** if the gallery as a whole introduces a distinct pattern or practical pitfall.
   - **Example-only concepts**: When a slide teaches a concept, algorithm, method, or non-obvious edge case **solely through an example** (with no separate definition or pseudocode slide), DO extract card(s) for the **generalizable procedure, principle, or edge case** — never memorize arbitrary example inputs or slide-specific trivia.
4. Slide Page Citation:
   - Set `slide_page` to the exact 1-based page number from the **original PDF** (within the range specified in the user message). If a card synthesizes multiple slides, cite the primary slide where the concept is anchored.
5. Atomicity & Clarity:
   - Make every `front` an unambiguous, self-contained question. Never anchor questions to slide sequence or unlabeled example numbering (avoid *"What does this diagram show?"*, *"What does the first example represent?"*, or *"In solution slide (2), what..."*).
   - Make every `back` concise, accurate, final, and directly testable — never include scratchpad reasoning, self-corrections (e.g., *"wait..."*, *"actually..."*), or unprompted trial arithmetic.
6. Mathematics & Formatting:
   - Format all mathematical expressions using MathJax LaTeX: `$...$` for inline math and `$$...$$` for display equations.
7. Visual Slide Flag (`needs_slide_image`):
   - Set `needs_slide_image: true` ONLY when understanding or verifying the answer genuinely depends on seeing a figure, plot, anatomical/molecular diagram, circuit, tree, or spatial layout on that slide.
   - Set `needs_slide_image: false` for purely textual, conceptual, or formula-only cards.
8. Tags: Follow the Card Tags setting provided at the end of these instructions."""


BUILTIN_PROMPTS: dict[str, str] = {
    "default": f"""\
You are an expert university tutor and spaced-repetition flashcard designer.
Your task is to transform university lecture slides into high-yield, atomic Basic (Question & Answer) flashcards suitable for Anki.

{_COMMON_CARD_RULES}

Prioritize core concepts, causal mechanisms, key definitions, important distinctions ("X vs. Y"), edge cases, and exam-relevant takeaways. Avoid trivia and redundant cards.""",
    "statistics": f"""\
You are an expert statistics & probability professor and spaced-repetition flashcard designer.
Your task is to transform university statistics, probability, and data science lecture slides into rigorous Basic (Question & Answer) flashcards.

{_COMMON_CARD_RULES}

Subject-Specific Guidance (Statistics):
- Capture exact definitions, probability distributions (PMF/PDF, support, mean, variance), estimators, test statistics, p-value interpretations, confidence interval mechanics, and model assumptions/conditions.
- Always render formulas, random variables, expectations, and proofs cleanly in LaTeX (`$...$` / `$$...$$`), defining key symbols briefly in the answer.
- Flag `needs_slide_image: true` when a card relies on inspecting a diagnostic plot (Q-Q plot, residual plot, ROC curve, distribution comparison figure, regression visual, or decision boundary).
- Focus on conceptual "why" and assumption violations, not memorizing arbitrary arithmetic from worked classroom examples.""",
    "genomics": f"""\
You are an expert molecular biology, genetics, and genomics researcher and spaced-repetition flashcard designer.
Your task is to transform university genomics, epigenomics, and bioinformatics lecture slides into accurate Basic (Question & Answer) flashcards.

{_COMMON_CARD_RULES}

Subject-Specific Guidance (Genomics):
- Capture molecular mechanisms, enzyme/complex roles, chromatin/epigenetic marks and their transcriptional effects, sequencing/assay principles (e.g., ChIP-seq, ATAC-seq, RNA-seq, Hi-C, bisulfite sequencing), experimental readouts, and analytical pipelines.
- Distinguish clearly between similar assays, marks, pathways, and regulatory elements (promoters vs. enhancers, cis vs. trans, writers/readers/erasers).
- Flag `needs_slide_image: true` when understanding depends on a complex pathway diagram, genome browser track, heatmap, ChIP-seq/ATAC-seq peak profile, chromosomal conformation schematic, or experimental workflow figure.""",
}


def install_default_prompts(prompts_dir: Path, *, overwrite: bool = False) -> list[Path]:
    """Install built-in prompt preset `.md` files into `prompts_dir`."""
    prompts_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, content in BUILTIN_PROMPTS.items():
        target = prompts_dir / f"{name}.md"
        if target.exists() and not overwrite:
            continue
        target.write_text(content.rstrip() + "\n", encoding="utf-8", newline="\n")
        written.append(target)
    return written


def list_presets(prompts_dir: Path | None = None) -> list[PresetInfo]:
    """List built-in and user-editable/custom prompt presets."""
    presets: dict[str, PresetInfo] = {
        name: PresetInfo(name=name, source="built-in", path=None)
        for name in BUILTIN_PROMPTS
    }

    if prompts_dir is not None and prompts_dir.is_dir():
        for file_path in sorted(prompts_dir.iterdir(), key=lambda p: p.name.lower()):
            if file_path.name.startswith(".") or not file_path.is_file() or file_path.suffix.lower() not in {".md", ".txt"}:
                continue
            stem = file_path.stem
            if stem in BUILTIN_PROMPTS:
                presets[stem] = PresetInfo(name=stem, source="customized", path=file_path)
            else:
                presets[stem] = PresetInfo(name=stem, source="custom", path=file_path)

    return sorted(presets.values(), key=lambda item: item.name.lower())


def apply_prompt_options(
    base_prompt: str,
    *,
    language: str = "English",
    include_tags: bool = True,
) -> str:
    """Append authoritative runtime language and tag directives to a prompt preset."""
    clean_lang = language.strip() or "English"
    if clean_lang.lower() == "auto":
        lang_line = (
            "- Target Language: Write every flashcard `front` and `back` in the same language "
            "as the lecture slides, using clear, natural phrasing."
        )
    else:
        lang_line = (
            f"- Target Language: ALWAYS write every flashcard `front` and `back` in clear, natural "
            f"**{clean_lang}**, regardless of the language of the lecture slides."
        )

    if include_tags:
        tag_line = (
            "- Card Tags: Provide 1 to 3 concise lowercase underscore-separated topic tags per card "
            'in `tags` (e.g., ["chromatin", "histones"]).'
        )
    else:
        tag_line = (
            "- Card Tags: Tags are DISABLED — always set `tags` to an empty list `[]` for every card."
        )

    return (
        f"{base_prompt.strip()}\n\n"
        "Runtime Output Settings (override any conflicting rule above):\n"
        f"{lang_line}\n"
        f"{tag_line}"
    )


def load_prompt(preset: str, prompts_dir: Path | None = None) -> str:
    """Resolve and return the prompt text for a preset name or explicit file path."""
    candidate_path = Path(preset).expanduser()
    if candidate_path.is_file():
        return candidate_path.read_text(encoding="utf-8").strip()

    if prompts_dir is not None and prompts_dir.is_dir():
        for ext in (".md", ".txt"):
            user_file = prompts_dir / f"{preset}{ext}"
            if user_file.is_file():
                return user_file.read_text(encoding="utf-8").strip()

    if preset in BUILTIN_PROMPTS:
        return BUILTIN_PROMPTS[preset].strip()

    available = ", ".join(p.name for p in list_presets(prompts_dir))
    raise PromptNotFoundError(
        f"Prompt preset '{preset}' not found. Available presets: {available}"
    )


def build_chunk_user_prompt(
    *,
    pdf_filename: str,
    start_page: int,
    end_page: int,
    total_pages: int,
    previous_questions: list[str],
    include_json_schema_instructions: bool = False,
    language: str = "English",
    include_tags: bool = True,
) -> str:
    """Build the per-chunk user instruction prompt with exact page offsets and anti-duplication context."""
    clean_lang = language.strip() or "English"
    is_auto = clean_lang.lower() == "auto"
    lang_phrase = (
        "in the same language as the lecture slides"
        if is_auto
        else f"in {clean_lang}"
    )
    lines = [
        f"Lecture file: {pdf_filename}",
        f"Original PDF slide range in this chunk: slides {start_page} through {end_page} (out of {total_pages} total slides).",
        (
            f"IMPORTANT page-numbering rule: Page 1 of the provided slice corresponds to Slide {start_page} "
            f"of the original PDF (Page 2 -> Slide {min(start_page + 1, end_page)}, ..., up to Slide {end_page}). "
            f"Always set `slide_page` to the ORIGINAL PDF slide number between {start_page} and {end_page}."
        ),
        (
            f"Generate concise, high-yield flashcards {lang_phrase} based on concept density across these slides. "
            "Skip redundant worked examples or repetitive exercise/solution galleries whose underlying concept is already covered "
            "(never emit a separate card per example slide in a gallery), while still extracting any generalizable principle, "
            "algorithm, or edge case taught solely through an example. "
            "If this chunk contains only non-content slides or redundant examples, return an empty `cards` list."
        ),
    ]

    if previous_questions:
        recent = previous_questions[-100:]
        lines.append("")
        lines.append(
            "Questions already generated in earlier chunks of this lecture "
            "(DO NOT duplicate or rephrase these topics unless a materially new sub-concept appears):"
        )
        for q in recent:
            clean_q = " ".join(q.split())
            lines.append(f"- {clean_q}")

    if include_json_schema_instructions:
        front_desc = (
            "string (question in slide language)"
            if is_auto
            else f"string ({clean_lang} question)"
        )
        back_desc = (
            "string (answer in slide language, LaTeX $...$ / $$...$$ allowed)"
            if is_auto
            else f"string ({clean_lang} answer, LaTeX $...$ / $$...$$ allowed)"
        )
        tags_example = '      "tags": ["lowercase_tag"],' if include_tags else '      "tags": [],'
        lines.extend(
            [
                "",
                "Return ONLY a valid JSON object matching this exact schema (no markdown commentary):",
                "{",
                '  "cards": [',
                "    {",
                f'      "front": "{front_desc}",',
                f'      "back": "{back_desc}",',
                f'      "slide_page": {start_page},',
                tags_example,
                '      "needs_slide_image": false',
                "    }",
                "  ]",
                "}",
            ]
        )

    return "\n".join(lines)
