# UniFlashcards

UniFlashcards turns folders of university lecture slide PDFs into clean, locally editable Markdown (`.md`) flashcards and uploads them directly into **Anki** on **Linux**, **macOS**, and **Windows**. You can study in any language, review or tweak cards in your favorite text editor anytime, and re-sync your edits straight to Anki with one command.

If you never used Anki for studying before, I'd advise you to look up the best settings for your use case and how to create an account.

> [!WARNING]
> This project is entirely vibecoded

---

## Model choice

The project is set up by default to use Gemini models, simply because Google AI Studio offers a free tier with limitations on the number of daily calls and tokens you can use.
I think it's a good place to start experimenting from.

A few quick observations on the models I tested:

- gemini 4 hydrogen: outputs great cards, it's great at understanding the material and generates just the right amounts of cards: doesn't skip topics but also doesn't create one card for trivial examples and useless info
- gemini 3.5 flash lite: I thought that given its cheap price, generous rate limits in free tier, and recent release date, this model would be fit for this relativelly easy task. Unfortunately, while the cards the model generated were all correct, compared to hydrogen it seemed like it was way too prone to skip over entire topics. I would not use this model simply out of the fear that it might overlook some important things you might need to memorize, but you can test it if you only want to use AI studio's free tier and know the original material very well already
- XiaoMi MiMo v2.6 flash: requires a some credit balance for the API to work; it's slightly worse than hydrogen in the sense that it's not as good at skipping useless info, but I slightly corrected this behaviour through its prompt. It's also EXTREMELY cheap (~0.10$ for 400+ pdf pages, with thinking enabled), and it's both smarter and more recent than 3.5 flash lite

In general, I'll stick with MiMo (thinking on) for a couple of reasons: its super low cost compared to its output quality, and the fact that its API work reliably.
MiMo is the only one I tested but I'm sure DeepSeek, Qwen or Kimi are also good choices

Unfortunately, Google has two main issues:
- right now, the API tends to give a 503 error (their servers struggle to keep up with model request) for both free and paid tier (less often) users
- to have a reliable output you need to use hydrogen (or likely 3.8 flash, which is going to cost as much as hydrogen from January onwards so no point in using it), which costs about 10x more than a chinese model

If you prefer a closed source frontier lab model you're free to use your own key but I can't find a reason to choose those over cheaper chinese models which could cover an entire semester worth of slides with 0.50$ instead of 5$.

## Step-by-Step Setup

### Step 1: Prepare Anki (Required Once)

1. Install and open **Anki** (desktop app).
2. Install the **AnkiConnect** add-on:
   - In Anki, open **Tools → Add-ons → Get Add-ons...** (on macOS, **Anki** menu bar → **Tools → Add-ons → Get Add-ons...**).
   - Paste the code **`2055492159`** and click **OK**.
3. **Quit and reopen Anki** so AnkiConnect starts listening on your computer.

### Step 2: Install `uv` and `uniflashcards`

First, install **`uv`** (the Python tool manager) if you do not have it yet:

- **macOS & Linux**:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Windows (PowerShell)**:
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

Next, download (clone) the repository, enter the `uniflashcards` folder, and install the `uniflashcards` command globally (works on Linux, macOS, and Windows):

```bash
git clone https://github.com/arex23/uniflashcards.git
cd uniflashcards
uv tool install --editable .
```

*(If `git` is not installed on your computer, you can also click **Code → Download ZIP** on [GitHub](https://github.com/arex23/uniflashcards), unzip it, open a terminal inside the extracted folder, and run `uv tool install --editable .`.)*

> **Tip:** If your terminal says `uniflashcards: command not found` right after installing, run `uv tool update-shell`, then close and reopen your terminal.

### Step 3: Run Initial Setup (`uniflashcards init`)

Run the setup wizard once:

```bash
uniflashcards init
```

It asks a few simple questions (your PDF folder, where to save `.md` flashcards, your preferred card language, whether to include tags, and your AI model) and creates your `config.toml` and `prompts/` folder automatically.

#### Where Your Files Live on Each OS

| OS | Config folder (`config.toml` & `.env`) | Editable prompts folder |
| --- | --- | --- |
| **Linux** | `~/.config/uniflashcards/` | `~/.config/uniflashcards/prompts/` |
| **macOS** | `~/Library/Application Support/uniflashcards/` | `~/Library/Application Support/uniflashcards/prompts/` |
| **Windows** | `%APPDATA%\uniflashcards\` *(usually `C:\Users\<You>\AppData\Roaming\uniflashcards\`)* | `%APPDATA%\uniflashcards\prompts\` |

### Step 4: Add Your AI API Key (`.env` File)

UniFlashcards reads your API key from a plain text file named `.env` inside your OS config folder (shown in the table above). Putting it in that global config folder means `uniflashcards` will find your key no matter which folder your terminal is currently in.

1. Get a free or paid API key (by default, UniFlashcards uses Google Gemini — create one at Google AI Studio).
2. Create a file named `.env` in your config folder with this line (no spaces around `=`, no quotes needed):

   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   ```

   *(If you use another provider like DeepSeek, OpenRouter, Groq, or OpenAI, add `DEEPSEEK_API_KEY=...`, `OPENROUTER_API_KEY=...`, etc. Local Ollama needs no API key.)*

3. Quickest way to create `.env` on each OS:

   - **Linux** (Terminal):
     ```bash
     printf 'GEMINI_API_KEY=your_actual_api_key_here\n' > ~/.config/uniflashcards/.env
     ```
   - **macOS** (Terminal — easiest since `~/Library` and dotfiles starting with `.` are hidden in Finder):
     ```bash
     printf 'GEMINI_API_KEY=your_actual_api_key_here\n' > "$HOME/Library/Application Support/uniflashcards/.env"
     ```
     *(Or in Finder: press `Cmd + Shift + G`, paste `~/Library/Application Support/uniflashcards`, and press `Cmd + Shift + .` to show hidden dotfiles.)*
   - **Windows** (PowerShell — avoids Notepad accidentally saving `.env.txt`):
     ```powershell
     Set-Content -Path "$env:APPDATA\uniflashcards\.env" -Value "GEMINI_API_KEY=your_actual_api_key_here" -Encoding UTF8
     ```
     *(If using Notepad: choose **Save as type: All Files (\*.\*)** and name it exactly `.env`, not `.env.txt`.)*

4. Verify that UniFlashcards sees your key (`Key Status` should say **`SET`**):

   ```bash
   uniflashcards profiles
   ```

> **Note:** Priority order if a key is set in multiple places is: your active terminal environment variable → `.env` in your current working directory → `.env` in your global OS config folder.

### Step 5: Organize Your PDFs & Generate Flashcards

If you set `input_root` (e.g. `~/Documents/Uni`) and `output_root` (e.g. `~/Documents/Flashcards`), put each course's lecture PDFs in its own subfolder:

```text
Documents/
├── Uni/
│   ├── Biology/
│   │   ├── 01_Cells.pdf
│   │   └── 02_DNA.pdf
│   └── Statistics/
│       └── 01_Probability.pdf
└── Flashcards/
    └── Biology/                 <- created automatically
        ├── attachments/         <- slide diagrams used on cards
        ├── 01_Cells.md
        └── 02_DNA.md
```

Preview without calling the AI or touching disk:

```bash
uniflashcards run Biology --dry-run
```

Generate the `.md` files and automatically upload them to Anki:

```bash
uniflashcards run Biology
```

Prefer to inspect and edit the `.md` files first before uploading to Anki? Pass `--no-sync`:

```bash
uniflashcards run Biology --no-sync
```

*(You can also pass any folder path directly even without `input_root`: `uniflashcards run ~/Downloads/Biology --out-dir ~/Documents/Flashcards/Biology`.)*

### Step 6: Edit Cards Locally & Sync Changes to Anki

Open any generated `.md` file in any text editor (VS Code, TextEdit, Notepad, Vim, etc.). Edit a question or answer, add a new card separated by `---`, or delete an unwanted card block, then sync to Anki:

```bash
uniflashcards sync Biology
```

You can also sync just one file, preview changes first, or keep cards in Anki even if you remove them from the `.md` file:

```bash
uniflashcards sync ~/Documents/Flashcards/Biology/01_Cells.md
uniflashcards sync Biology --dry-run
uniflashcards sync Biology --no-delete
```

**What a generated `.md` file looks like:**

```markdown
---
deck: Biology::01_Cells
tags:
- biology
- lesson_01
---

<!--ID:1734567890123-->
### Front

What is the primary role of mitochondria in eukaryotic cells?

### Back

They generate most cellular ATP via oxidative phosphorylation across the inner mitochondrial membrane.

![Slide 4](attachments/Biology_01_Cells_slide_04.png)

*(Slide 4)*

Tags: organelles metabolism

---

### Front

Why is the inner mitochondrial membrane folded into cristae?

### Back

Cristae greatly increase surface area for electron transport chain complexes and ATP synthase.

*(Slide 5)*
```

> **Editing rules:** Keep the `<!--ID:...-->` line right above `### Front` for existing cards so UniFlashcards updates that Anki card in place (preserving your review history). Never copy an `<!--ID:...-->` onto a new card—leave new cards without an ID and `sync` will create them and write in their new IDs automatically.

---

## Practical `config.toml` Cheatsheet

Open `config.toml` inside your OS config folder (see Step 3) in any text editor. Below are the most useful copy-paste changes organized by what you want to achieve.

### 1. Study in Another Language

By default, cards are generated in English regardless of slide language. Change `language` under `[general]` (or pass `--language` / `-l` on the command line):

```toml
[general]
language = "Italian"   # Examples: "Italian", "Spanish", "German", "French", "Japanese"
```

Want cards to automatically match whatever language each lecture PDF is written in? Set:

```toml
[general]
language = "auto"
```

One-off override from the terminal:

```bash
uniflashcards run Biology --language Italian
uniflashcards run Biology -l auto
```

### 2. Turn Off Flashcard Tags

If you prefer clean cards in Anki with zero tags, set `include_tags = false` under `[general]`:

```toml
[general]
include_tags = false
```

Or pass `--no-tags` for a single run (or `--tags` to turn them back on temporarily, including with `render`):

```bash
uniflashcards run Biology --no-tags
uniflashcards render Biology --no-tags
```

### 3. Automatic Daily-Quota Fallback (Don't Stop Halfway on Free Tier)

Free AI tiers often cap how many requests a strong model can run per day. If your primary model runs out of its daily allowance partway through a folder of 15 PDFs, UniFlashcards can **automatically switch to backup models** and keep going without losing progress.

Add `fallback_models` under `[providers.gemini]` ordered from your favorite model to your safest high-quota backup:

```toml
[providers.gemini]
type = "gemini"
model = "gemini-2.5-flash"
fallback_models = ["gemini-2.5-flash-lite", "gemini-2.0-flash"]
fallback_on_transient = false   # set true to ALSO switch backups if a server stays overloaded (503) after retries
```

How it works in plain terms:
- **Daily limit hit (429 PerDay):** UniFlashcards does not waste time waiting—it immediately switches to the next model in `fallback_models` and finishes the lecture.
- **Temporary slow-down (RPM / 503):** It waits a few seconds and retries the same model up to 5 times. Set `fallback_on_transient = true` if you also want it to move to a backup model when those retries still fail.
- **Keep your requests calm on free tiers:** Under `[general]`, set `requests_per_minute = 5` (or `10`) so UniFlashcards spaces out API calls automatically instead of hitting per-minute limits.

### 4. Non-English Anki Installations (`anki_note_type` / Fields)

If your Anki interface is not in English, Anki's built-in Basic note type and fields may have translated names (for example, `Base` in Italian/French, `Einfach` in German, or `Básico` in Spanish, and fields like `Fronte`/`Retro` or `Vorderseite`/`Rückseite`).

Check your note type and field names inside Anki (**Tools → Manage Note Types → Fields...**), then set them under `[general]`:

```toml
[general]
anki_note_type = "Base"
anki_front_field = "Fronte"
anki_back_field = "Retro"
```

### 5. Useful Everyday `[general]` Options

| Option | Default | What it does practically |
| --- | --- | --- |
| `input_root` | `""` | Parent folder of your course PDF folders (`~/Documents/Uni`) so you can type `uniflashcards run Stats`. |
| `output_root` | `""` | Parent folder where generated course `.md` folders are saved (`~/Documents/Flashcards`). |
| `deck_mode` | `"subdeck"` | `"subdeck"` creates `Course::Lecture` subdecks in Anki; `"flat"` puts all lectures in one `Course` deck. |
| `embed_visual_slides` | `true` | Set `false` to skip rendering slide PNG screenshots for diagrams/plots. |
| `auto_sync` | `true` | Automatically upload newly created `.md` files to Anki at the end of `uniflashcards run`. |
| `auto_launch_anki` | `true` | Automatically opens Anki if it isn't running yet when syncing. |
| `delete_removed_cards` | `true` | When you delete a card from a local `.md` file and run `sync`, delete it in Anki too. |
| `anki_cmd` | `""` | Custom command if Anki isn't auto-detected (e.g. `"/Applications/Anki.app"` on macOS, `"flatpak run net.ankiweb.Anki"` on Linux, or `"C:\\Program Files\\Anki\\anki.exe"` on Windows). |
| `ankiweb_sync` | `false` | Set `true` to trigger Anki's AnkiWeb cloud sync right after local upload finishes. |
| `concurrency` | `4` | How many PDFs to process in parallel (`1`–`2` is gentler on free-tier APIs). |
| `requests_per_minute` | `0` | `0` = no limit; set `5`–`15` to stay smoothly under free-tier per-minute caps. |

### 6. Per-Course Shortcuts (`[profiles.<name>]`)

Create a `[profiles.<course>]` block in `config.toml` so a course automatically uses its own language, subject prompt, tag setting, or model whenever you run `uniflashcards run Stats` (or `uniflashcards run --profile stats`):

```toml
[profiles.stats]
preset = "statistics"        # built-in presets: "default", "statistics", "genomics"
language = "Italian"         # override global language just for this course
include_tags = false         # omit tags just for this course
deck_mode = "flat"           # put all lectures into one "Stats" deck

[profiles.bio]
preset = "genomics"
language = "auto"            # match whatever language the slides are in
model = "gemini-2.5-pro"     # use a stronger model for this course
```

### 7. Using Other AI Providers (DeepSeek, OpenRouter, Groq, Local Ollama)

Add any OpenAI-compatible provider block to `config.toml`, put its API key in `.env` (except Ollama, which needs no key), and either pass `--provider <name>` or set `default_provider = "<name>"` under `[general]`:

```toml
# Cloud text-only (fast & cheap — reads extracted PDF text)
[providers.deepseek]
type = "openai_compat"
base_url = "https://api.deepseek.com/v1"
model = "deepseek-chat"
api_key_env = "DEEPSEEK_API_KEY"
input_mode = "text"

# Cloud vision via OpenRouter (reads slide images — sees plots & diagrams)
[providers.openrouter]
type = "openai_compat"
base_url = "https://openrouter.ai/api/v1"
model = "qwen/qwen2.5-vl-72b-instruct"
api_key_env = "OPENROUTER_API_KEY"
input_mode = "images"
image_dpi = 96

# Local & completely offline via Ollama (no API key required)
[providers.ollama]
type = "openai_compat"
base_url = "http://localhost:11434/v1"
model = "qwen2.5vl:7b"
api_key_env = ""
input_mode = "images"
max_pages_per_chunk = 8
```

### 8. Customizing Prompt Presets

View built-in presets (`default`, `statistics`, `genomics`) and find your prompts folder:

```bash
uniflashcards presets
uniflashcards presets --show statistics
```

Edit any `.md` file inside your `prompts/` folder (e.g. `statistics.md`), or drop in your own `anatomy.md` and use `--preset anatomy`. Your `language` and `include_tags` settings are applied automatically on top of any preset.

---

## CLI Command Quick Reference

| Command | What it does |
| --- | --- |
| `uniflashcards init` | Interactive setup wizard creating `config.toml` and `prompts/`. |
| `uniflashcards run <course-or-folder>` | Generate `.md` cards from PDFs and sync them to Anki (use `--dry-run`, `--no-sync`, `--language`, `--no-tags`, `--force`). |
| `uniflashcards sync <course-folder-or-file.md>` | Upload local `.md` edits, new cards, images, and deletions to Anki (use `--dry-run`, `--no-delete`, `--ankiweb-sync`). |
| `uniflashcards render <course-or-folder>` | Re-build `.md` files and slide PNGs from the local cache with zero AI calls (add `--flat-deck`, `--no-images`, `--no-tags`, `--sync`). |
| `uniflashcards presets` | List prompt presets and show where to edit them (`--show NAME` prints a preset). |
| `uniflashcards profiles` | Check loaded config paths, profiles, and whether each provider's API key is `SET` or `MISSING`. |

---

## Troubleshooting

- **"Could not connect to AnkiConnect at http://127.0.0.1:8765"**
  - Make sure **Anki** is open and add-on **`2055492159`** (AnkiConnect) is installed, then restart Anki once.
  - If Anki fails to auto-launch, set `anki_cmd` in `config.toml` (e.g., `anki_cmd = "/Applications/Anki.app"` on macOS or `"flatpak run net.ankiweb.Anki"` on Linux).
- **"Anki note type 'Basic' not found" or missing field error**
  - Your Anki uses a non-English or custom note type name. Check the exact name in Anki (**Tools → Manage Note Types**) and update `anki_note_type`, `anki_front_field`, and `anki_back_field` in `config.toml`.
- **`uniflashcards profiles` says API key is `MISSING`**
  - Verify the `.env` file is named `.env` (not `.env.txt` on Windows) inside your OS config folder from Step 3, and contains `GEMINI_API_KEY=...` with no extra spaces or quotes.
- **`uniflashcards: command not found` after installation (macOS / Linux)**
  - Run `uv tool update-shell` and restart your terminal so `~/.local/bin` is on your `PATH`.

---

## Development & Tests

```bash
uv run pytest -v
```
