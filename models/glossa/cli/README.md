# `glossa` CLI (`glossa-cli`)

Zero-dependency pure-Rust (`#![forbid(unsafe_code)]`) Markdown translator, `.glx` binary lexicon extender, and `chrF` evaluator powered by `glossa-core`.

- **Zero extra third-party crates**: depends solely on `glossa-core` (`< 2s` incremental compile).
- **Multi-threaded shared engine**: shares a single immutable `GlossaEngine` (`Send + Sync`) across worker threads via `std::thread::scope` with zero weight duplication (`~60 ms` Q4->INT8 startup load, `~220–335 zh-chars/s` on Markdown at 4 threads, `~890–985 chars/s` on TSV eval at 8 threads).
- **Lossless Markdown preservation**: YAML frontmatter, fenced code blocks, inline code, URLs, file paths, and tables stay intact.

## Build

```bash
cargo build --release -p glossa-cli
# Binary: target/release/glossa
```

## Model Auto-Discovery

`glossa` automatically searches for `glossa_en2zh_v6_q4_mixed.glm` (or `glossa_en2zh_v5_q4_mixed.glm`), `glossa_en2zh_v5_6.glx` (or `glossa_en2zh_v5_5.glx`), and `glossa_vocab_32k.json` in:

1. Explicit `--model`, `--lexicon`, `--vocab` flags
2. `$GLOSSA_MODEL_DIR`
3. `./studio/public/models` (or ancestor repository `studio/public/models`)
4. `$XDG_CACHE_HOME/tensa-zoo/models` and `~/.cache/tensa-zoo/models`

If weights are missing, run `make fetch-all-weights` from the `tensa-zoo` root.

## Usage

### 1. Translate a Single File, Stdin, or a Directory Tree

```bash
# Single Markdown file -> output file (4 threads)
glossa translate post.md -o post.zh.md --mode greedy --jobs 4

# Single file -> stdout
glossa translate post.md

# Stdin -> stdout
cat post.md | glossa translate - --mode auto

# Recursive directory translation (preserves folder structure)
glossa translate docs/en -o docs/zh --jobs 4

# In-place translation with a per-project deterministic TSV glossary
glossa translate docs/ --in-place --glossary project_terms.tsv
```

Per-project `--glossary <TSV>` lines use `source<TAB>target` (with optional 3rd column domain mask; `#` comments and blank lines are ignored).

### 2. Extend or Inspect a `.glx` v1 Lexicon Pack

Replaces offline Python `.glx` scripts with a pure-Rust extender that preserves the base `.glx` CSR shortlist and `core_vocab` verbatim while merging curated TSV terms:

```bash
# Extend v5.5 -> v5.6 with curated systems/AI/engineering idioms
glossa lexicon extend studio/public/models/glossa_en2zh_v5_5.glx \
  --terms models/glossa/cli/data/v5_6_idioms.tsv \
  -o /tmp/glossa_en2zh_v5_6.glx

# Inspect header stats (or pass --dump to print entries as TSV)
glossa lexicon inspect /tmp/glossa_en2zh_v5_6.glx
```

Terms TSV columns: `source<TAB>primary[<TAB>alt[<TAB>domain_mask]]`, where `domain_mask` accepts pipe-joined names (`GENERAL`, `SYSTEMS`, `AI_ML`, `CLOUD_WEB`, `FINANCE`, `SCIENCE`, `TECH` = `SYSTEMS|AI_ML|CLOUD_WEB`) or hex/decimal values.

### 3. Evaluate `chrF` on an `en\tzh` TSV Dataset

Computes corpus-level and mean sentence-level `chrF` (character `1..=6`-gram F-score, `beta = 2`, whitespace stripped to match `sacrebleu` / WMT24++):

```bash
glossa eval-chrf wmt24pp_en_zh_clean.tsv --max-samples 200 --mode greedy --jobs 8
```
