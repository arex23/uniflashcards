# UniFlashcards

A cross-platform Python CLI (**Linux** & **Windows 11**) that converts folders of university lecture slide PDFs into clean, locally editable Markdown flashcard files and syncs them **directly to Anki** via **AnkiConnect** — using Gemini native PDF vision or any OpenAI-compatible provider (DeepSeek, OpenRouter, Groq, Xiaomi MiMo, local Ollama).

## Features

- **Local Editable Markdown as Source of Truth**: Clean standard Markdown `.md` files with YAML frontmatter (`deck`, `tags`), `### Front` / `### Back` sections, `---` card separators, standard `![Slide N](attachments/...)` links, MathJax LaTeX (`$...$` / `$$...$$`), and hidden `<!--ID:...-->` Anki note trackers. Edit cards in any text editor and sync changes back to Anki anytime.
- **Direct AnkiConnect Sync (No Obsidian Needed)**: Uploads new notes, slide PNGs (`collection.media`), edits (fields, tags, deck moves), and deletions directly to Anki via AnkiConnect (`2055492159`), auto-launching Anki if needed.
- **Concept-Density Generation**: Generates English flashcards by concept density (0 cards on fluff/title slides, synthesized cards across multi-slide concepts, atomic cards on dense slides) with editable subject prompt presets (`default`, `statistics`, `genomics`).
- **Smart Visual Slide Embedding**: Automatically renders slides flagged as figure/diagram-dependent to PNG via `PyMuPDF` into each course's `attachments/` subfolder (`<output_root>/<Course>/attachments/`).
- **Long PDF Chunking & Deduplication**: Splits PDFs larger than `max_pages_per_chunk` (default 30), preserves exact original slide numbers, and passes prior questions across chunks to avoid duplicates.
- **Re-run Safety & Local Cache**: Tracks PDF SHA-256 hashes + cached `LectureDeck` JSON and synced note IDs in SQLite, skips unchanged PDFs, supports zero-API `render` from cache, and backs up `.md` files containing `<!--ID:...-->` tags before overwriting under `--force`.
- **Parallel + Rate-Limit Friendly**: Configurable concurrency (`--concurrency`, default 4) and optional `--rpm` throttle with automatic exponential-backoff retries on HTTP 429 / 5xx errors.

## Prerequisites

1. Install **Anki** and the **[AnkiConnect](https://ankiweb.net/shared/info/2055492159)** add-on (`Tools` -> `Add-ons` -> `Get Add-ons...` -> code `2055492159`), then restart Anki once.

## Installation (`uv`)

Install as a global editable CLI tool on **CachyOS / Linux** or **Windows 11**:

```bash
uv tool install --editable .
```

Or run directly inside the project environment:

```bash
uv sync
uv run uniflashcards --help
```

## Quick Start

1. **Initialize configuration and prompt presets**:

   ```bash
   uniflashcards init
   ```

   This creates:
   - Linux: `~/.config/uniflashcards/config.toml` and `~/.config/uniflashcards/prompts/`
   - Windows 11: `%APPDATA%\uniflashcards\config.toml` and `%APPDATA%\uniflashcards\prompts\`

2. **Add your API key**:
   Set `GEMINI_API_KEY` in your shell or create a `.env` file (see `.env.example`) in the config directory or project root.

3. **Preview, generate `.md` flashcards, and sync directly to Anki**:

   ```bash
   uniflashcards run ~/Downloads/Epigenomics --out-dir ~/Documents/Flashcards/Epigenomics --deck Epigenomics --preset genomics --dry-run
   uniflashcards run ~/Downloads/Epigenomics --out-dir ~/Documents/Flashcards/Epigenomics --deck Epigenomics --preset genomics
   ```

   Pass `--no-sync` if you want to generate `.md` files first, review/edit them in your text editor, and upload later.

4. **Course Folder Shorthand (`input_root` & `output_root`)**:

   When `input_root` (e.g. `~/Documents/Uni`) and `output_root` (e.g. `~/Documents/Flashcards`) are set in `config.toml`, drop PDFs into `~/Documents/Uni/<Course>/` (such as `~/Documents/Uni/Stats/`) and pass the course name (or path / `--profile`) explicitly:

   ```bash
   uniflashcards run Stats --dry-run   # preview only Stats/ without touching sibling folders
   uniflashcards run Stats             # generate .md flashcards and auto-sync to Anki
   uniflashcards sync Stats            # sync local .md edits (or a single .md file) to Anki
   uniflashcards render Stats          # re-render Stats/ from cache without AI API calls
   ```

   Flashcards are written to `<output_root>/<Course>/` (e.g. `~/Documents/Flashcards/Stats/`), with visual slide PNGs inside `<output_root>/<Course>/attachments/`. A course argument or `--profile` is always required so unrelated folders inside `input_root` (such as past exams) are never scanned accidentally.

5. **Edit flashcards locally and sync changes to Anki**:

   Open any generated `.md` file in your preferred editor (VS Code, Neovim, Notepad++, etc.) to refine questions, answers, tags, or remove unwanted cards, then sync only your Markdown changes to Anki:

   ```bash
   uniflashcards sync Stats
   uniflashcards sync ~/Documents/Flashcards/Stats/01_Intro.md
   uniflashcards sync Stats --no-delete   # keep cards in Anki even if removed from .md
   uniflashcards sync Stats --dry-run     # preview added/updated/deleted counts
   ```

6. **Re-render from cache without API calls** (e.g. switching to `--flat-deck` or `--no-images`):

   ```bash
   uniflashcards render Stats --flat-deck --no-images
   ```

## Generated Markdown Format

```markdown
---
deck: Epigenomics::03_Histone_Modifications
tags:
- epigenomics
- lesson_03
---

<!--ID:1700001234567-->
### Front

What is the primary chemical effect of histone acetylation on chromatin structure?

### Back

Histone acetyltransferases (HATs) add an acetyl group to positively charged lysine residues on histone tails, neutralizing their charge.

*(Slide 4)*

Tags: chromatin histones

---

<!--ID:1700001234568-->
### Front

What does the binomial probability mass function express for $k$ successes in $n$ independent trials?

### Back

$$P(X = k) = \binom{n}{k} p^k (1 - p)^{n - k}$$

![Slide 11](attachments/Epigenomics_03_Histone_Modifications_slide_11.png)

*(Slide 11)*

Tags: distributions formulas
```

## CLI Commands

| Command | Description |
| --- | --- |
| `uniflashcards init` | Interactive (or `--non-interactive`) setup for `config.toml`, prompt presets, AnkiConnect settings, and API key checks. |
| `uniflashcards run [INPUT_DIR]` | Generate `.md` flashcards for a course name (`Stats`), folder path, or `--profile` and optionally auto-sync to Anki (`--provider`, `--model`, `--fallback-models`, `--out-dir`, `--deck`, `--flat-deck/--subdeck`, `--preset`, `--chunk-size`, `--images/--no-images`, `--concurrency`, `--rpm`, `--force`, `--dry-run`, `--sync/--no-sync`, `--launch-anki/--no-launch-anki`, `--delete/--no-delete`, `--anki-url`, `--ankiweb-sync`). |
| `uniflashcards sync [TARGET]` | Sync local `.md` flashcard files (or a single `.md` file) and edits directly to Anki via AnkiConnect (`--profile`, `--anki-url`, `--note-type`, `--delete/--no-delete`, `--launch-anki/--no-launch-anki`, `--ankiweb-sync`, `--dry-run`). |
| `uniflashcards render [INPUT_DIR]` | Re-render `.md` files and slide PNGs from locally cached JSON with zero AI API calls (add `--sync` to also push to Anki). |
| `uniflashcards presets` | List prompt presets and show the customizable prompts directory (`--show NAME` prints a preset). |
| `uniflashcards profiles` | List configured folders, AnkiConnect settings, course profiles, and providers from `config.toml`. |

## Automatic Daily-Quota Fallback

If a provider hits a daily quota (RPD) limit (HTTP 429 `PerDay`), UniFlashcards skips retrying the exhausted model and immediately falls back to the next model in `fallback_models` (configured per provider/profile in `config.toml` or via `--fallback-models`):

```toml
[providers.gemini]
type = "gemini"
model = "gemini-4-hydrogen"
fallback_models = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
```

## Provider Configuration Examples

Add any OpenAI-compatible provider block to `config.toml`:

```toml
[providers.deepseek]
type = "openai_compat"
base_url = "https://api.deepseek.com/v1"
model = "deepseek-chat"
api_key_env = "DEEPSEEK_API_KEY"
input_mode = "text"
max_pages_per_chunk = 20

[providers.openrouter]
type = "openai_compat"
base_url = "https://openrouter.ai/api/v1"
model = "qwen/qwen2.5-vl-72b-instruct"
api_key_env = "OPENROUTER_API_KEY"
input_mode = "images"
max_pages_per_chunk = 15

[providers.ollama]
type = "openai_compat"
base_url = "http://localhost:11434/v1"
model = "qwen2.5vl:7b"
api_key_env = ""
input_mode = "images"
max_pages_per_chunk = 8
```

## Development & Tests

```bash
uv run pytest -v
```
