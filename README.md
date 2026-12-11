# UniFlashcards

A cross-platform Python CLI (**Linux** & **Windows 11**) that converts folders of university lecture slide PDFs into ready-to-scan `Obsidian_to_Anki` Markdown files using Gemini native PDF vision or any OpenAI-compatible provider (DeepSeek, OpenRouter, Groq, Xiaomi MiMo, local Ollama).

## Features

- **Minimal `Obsidian_to_Anki` Markdown**: Basic (Q&A) `START` / `END` blocks with `TARGET DECK`, `FILE TAGS`, LaTeX (`$...$` / `$$...$$`), and `*(Slide N)*` citations — zero clutter.
- **Concept-Density Generation**: Generates English flashcards by concept density (0 cards on fluff/title slides, synthesized cards across multi-slide concepts, atomic cards on dense slides) with editable subject prompt presets (`default`, `statistics`, `genomics`).
- **Smart Visual Slide Embedding**: Automatically renders slides flagged as figure/diagram-dependent to PNG via `PyMuPDF` into your Obsidian attachments folder (`![[...png]]`).
- **Long PDF Chunking & Deduplication**: Splits PDFs larger than `max_pages_per_chunk` (default 30), preserves exact original slide numbers, and passes prior questions across chunks to avoid duplicates.
- **Re-run Safety & Local Cache**: Tracks PDF SHA-256 hashes + cached `LectureDeck` JSON in SQLite, skips unchanged files, supports zero-API `render` from cache, and backs up files containing `<!--ID:...-->` Anki sync tags before overwriting under `--force`.
- **Parallel + Rate-Limit Friendly**: Configurable concurrency (`--concurrency`, default 3) and optional `--rpm` throttle with automatic exponential-backoff retries on HTTP 429 / 5xx errors.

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

3. **Preview with `--dry-run` and run**:

   ```bash
   uniflashcards run ~/Downloads/Epigenomics --out-dir ~/Documents/ObsidianVault/University/Epigenomics --deck Epigenomics --preset genomics --dry-run
   uniflashcards run ~/Downloads/Epigenomics --out-dir ~/Documents/ObsidianVault/University/Epigenomics --deck Epigenomics --preset genomics
   ```

4. **Course Folder Shorthand (`input_root` & `output_root`)**:

   When `input_root` (e.g. `~/Documents/Uni`) and `output_root` (e.g. `Flashcards/Active`) are set in `config.toml`, drop PDFs into `~/Documents/Uni/<Course>/` (such as `~/Documents/Uni/Stats/`) and pass the course name (or path / `--profile`) explicitly each time:

   ```bash
   uniflashcards run Stats --dry-run   # preview only Stats/ without touching sibling folders
   uniflashcards run Stats             # generate flashcards for Stats/
   uniflashcards render Stats          # re-render Stats/ from cache without API calls
   ```

   Flashcards are written to `<obsidian_vault>/<output_root>/<Course>/` (e.g. `~/Documents/Vault1/UniVault/Flashcards/Active/Stats/`). A course argument or `--profile` is always required so unrelated folders inside `input_root` (such as past exams) are never scanned accidentally. You can also define optional `[profiles.<course>]` sections (for example `preset = "statistics"`) without repeating folder paths.

5. **Using a named course profile**:

   ```bash
   uniflashcards run --profile stats
   ```

6. **Re-render from cache without API calls** (e.g. switching to `--flat-deck` or `--no-images`):

   ```bash
   uniflashcards render Stats --flat-deck --no-images
   ```

## CLI Commands

| Command | Description |
| --- | --- |
| `uniflashcards init` | Interactive (or `--non-interactive`) setup for `config.toml`, prompt presets, and API key checks. |
| `uniflashcards run [INPUT_DIR]` | Generate flashcards for a required course name (`Stats`), folder path, or `--profile` (`--provider`, `--model`, `--fallback-models`, `--out-dir`, `--deck`, `--flat-deck/--subdeck`, `--preset`, `--chunk-size`, `--images/--no-images`, `--concurrency`, `--rpm`, `--force`, `--dry-run`, `--open/--no-open`). |
| `uniflashcards render [INPUT_DIR]` | Re-render `.md` files and slide PNGs from locally cached JSON for a course name, folder path, or `--profile` with zero AI API calls. |
| `uniflashcards presets` | List prompt presets and show the customizable prompts directory (`--show NAME` prints a preset). |
| `uniflashcards profiles` | List configured folders, course profiles, and providers from `config.toml`. |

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
