# `glossa` CLI (`glossa-cli`)

Zero-dependency pure-Rust (`#![forbid(unsafe_code)]`) Markdown translator, macOS clipboard helper, `.glx` binary lexicon extender, and `chrF` evaluator powered by `glossa-core`.

- **Zero extra third-party crates**: depends solely on `glossa-core` (`< 2s` incremental compile).
- **Multi-threaded shared engine**: shares a single immutable `GlossaEngine` (`Send + Sync`) across worker threads via `std::thread::scope` with zero weight duplication (`~60 ms` Q4->INT8 startup load, `~220–335 zh-chars/s` on Markdown at 4 threads, `~890–985 chars/s` on TSV eval at 8 threads).
- **Lossless Markdown preservation**: YAML frontmatter, fenced code blocks, inline code, URLs, file paths, and tables stay intact.

## Install Globally (macOS / Linux)

From the `tensa-zoo` repository root, install `glossa` into `~/.cargo/bin/glossa` and bootstrap the local model cache in `~/.cache/tensa-zoo/models/`:

```nu
make install-glossa
glossa --version
```

`make install-glossa`:
1. Installs the release binary with `cargo install --path models/glossa/cli --locked --force`.
2. Populates `~/.cache/tensa-zoo/models/` with `glossa_en2zh_v6_q4_mixed.glm`, `glossa_en2zh_v5_6.glx`, and `glossa_vocab_32k.json` — copying locally from `studio/public/models/` in `< 0.5s` when present, or downloading from Hugging Face automatically.

Or build locally without installing:

```nu
cargo build --release -p glossa-cli
# Binary: target/release/glossa
```

## Model Auto-Discovery

`glossa` automatically searches for `glossa_en2zh_v6_q4_mixed.glm` (or `glossa_en2zh_v5_q4_mixed.glm`), `glossa_en2zh_v5_6.glx` (or `glossa_en2zh_v5_5.glx`), and `glossa_vocab_32k.json` in:

1. Explicit `--model`, `--lexicon`, `--vocab` flags
2. `$env.GLOSSA_MODEL_DIR`
3. `./studio/public/models` (or ancestor repository `studio/public/models`)
4. `$env.XDG_CACHE_HOME/tensa-zoo/models` and `~/.cache/tensa-zoo/models`

## Daily Workflows (Nushell & macOS)

### 1. Instant Clipboard Translation (`glossa clip`)

On macOS, `glossa clip` reads from `pbpaste`, translates offline in `< 100 ms`, prints Chinese to stdout, and with `--copy` writes the translation straight back to the clipboard via `pbcopy`:

```nu
# Print clipboard translation to stdout
glossa clip

# Translate clipboard and replace clipboard contents (paste immediately with Cmd+V)
glossa clip --copy

# Higher-quality auto mode + custom glossary, silent stderr for scripts/Raycast
glossa clip --mode auto --glossary glossary.tsv --copy -q
```

On Linux or Windows, pipe your system clipboard utility into `glossa translate - -q`.

### 2. Raycast Script Command (One-Shortcut Global Translation)

Save the 5-line script below into your Raycast Script Commands folder (e.g. `~/Scripts/raycast/glossa-clip.sh`), run `chmod +x`, and bind a global hotkey (e.g. `Option+Shift+T`):

```bash
#!/usr/bin/env bash
# @raycast.schemaVersion 1
# @raycast.title Glossa: Clipboard EN->ZH
# @raycast.mode silent
"$HOME/.cargo/bin/glossa" clip --copy -q
```

Highlight any English paragraph anywhere on macOS -> `Cmd+C` -> trigger hotkey -> `Cmd+V` Chinese offline.

### 3. Clean Piping with `-q` / `--quiet`

Pass `-q` (or `--quiet`) on `translate` or `clip` to suppress stderr timing/progress stats when piping into scripts, editors, or Nushell pipelines:

```nu
# Pipe a single sentence from Nushell
"Work-stealing schedulers minimize tail latency." | glossa translate - -q

# Translate a file into a Nushell variable or another file cleanly
open draft.md | glossa translate - --mode auto -q | save --force draft.zh.md

# Translate a file to disk without stderr summary output
glossa translate post.md -o post.zh.md -q
```

### 4. Batch-Translate a Markdown Blog Directory (e.g. `qiaopang` EN -> ZH Drafts)

Translate an entire directory tree of English Markdown posts while preserving folder layout, YAML frontmatter, code fences, and inline code:

```nu
# Translate an entire blog directory (4 threads + optional project glossary)
glossa translate content/posts/en -o content/posts/zh --mode auto --jobs 4 --glossary glossary.tsv

# Inspect generated drafts in Nushell
glob content/posts/zh/**/*.md | length

# Override a custom model cache location in Nushell when needed
$env.GLOSSA_MODEL_DIR = ($env.HOME | path join ".cache" "tensa-zoo" "models")
glossa translate docs/en -o docs/zh --jobs 4
```

Per-project `--glossary <TSV>` lines use `source<TAB>target` (with optional 3rd column domain mask; `#` comments and blank lines are ignored).

### 5. Single File, Stdin, and In-Place Translation

```nu
# Single Markdown file -> output file (4 threads)
glossa translate post.md -o post.zh.md --mode greedy --jobs 4

# Single file -> stdout
glossa translate post.md

# In-place translation with a per-project deterministic TSV glossary
glossa translate docs/ --in-place --glossary project_terms.tsv
```

### 6. Extend or Inspect a `.glx` v1 Lexicon Pack

Pure-Rust `.glx` extender that preserves the base `.glx` CSR shortlist and `core_vocab` verbatim while merging curated TSV terms:

```nu
# Extend v5.5 -> v5.6 with curated systems/AI/engineering idioms
glossa lexicon extend studio/public/models/glossa_en2zh_v5_5.glx --terms models/glossa/cli/data/v5_6_idioms.tsv -o /tmp/glossa_en2zh_v5_6.glx

# Inspect header stats (or pass --dump to print entries as TSV)
glossa lexicon inspect /tmp/glossa_en2zh_v5_6.glx
```

Terms TSV columns: `source<TAB>primary[<TAB>alt[<TAB>domain_mask]]`, where `domain_mask` accepts pipe-joined names (`GENERAL`, `SYSTEMS`, `AI_ML`, `CLOUD_WEB`, `FINANCE`, `SCIENCE`, `TECH` = `SYSTEMS|AI_ML|CLOUD_WEB`) or hex/decimal values.

### 7. Evaluate `chrF` on an `en\tzh` TSV Dataset

Computes corpus-level and mean sentence-level `chrF` (character `1..=6`-gram F-score, `beta = 2`, whitespace stripped to match `sacrebleu` / WMT24++):

```nu
glossa eval-chrf wmt24pp_en_zh_clean.tsv --max-samples 200 --mode greedy --jobs 8
```
