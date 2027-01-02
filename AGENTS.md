# tensa-zoo

IMPORTANT: Never enter plan mode automatically unless the user explicitly asks for it or the task genuinely requires clarification before work can proceed.

## Project Overview & Architectural Boundaries

`tensa-zoo` is a **pure-Rust, zero-Python** hub for ultra-compact edge and browser AI models built on:

- `crates/tensa-zoo-rt/`: Shared `#![forbid(unsafe_code)]`, zero-dependency, zero-`libm` Rust & WebAssembly SIMD128 runtime foundation.
- `models/<name>/core/`: Per-model inference engines (workspace members, native + `wasm32-unknown-unknown` with `simd128` / `relaxed-simd`).
- `models/<name>/web/`: TypeScript browser SDKs built and tested with Bun.
- `models/<name>/train/`: Standalone `tensa` GPU trainers (excluded from the root Cargo workspace).
- `studio/`: Unified bilingual (`EN` / `zh-CN`) Landing Page + pluggable Tensa-Zoo Studio (Vite + React + Tailwind v4, served locally via `bun studio/serve.ts` and deployed to GitHub Pages).

Key invariants:
- **Zero Python**: Keep all runtime, packing, pruning, serving, and build tooling in pure Rust or TypeScript/Bun. Never introduce Python scripts or PyTorch dependencies.
- **Safety & Determinism**: Keep `#![forbid(unsafe_code)]` across workspace crates (`[workspace.lints.rust]` enforces `unsafe_code = "forbid"`). Do not use `unwrap()`, `expect()`, `dbg!()`, `todo!()`, `unimplemented!()`, or `println!()` in library/runtime code.
- **DRY Shared Runtime**: Put reusable math, SIMD128, binary weight decoding, tokenization, and audio primitives in `crates/tensa-zoo-rt` rather than duplicating them across models.

## Worktrees & Parallel Builds (`wt` + `rbuild`)

Use `wt` (Worktrunk) for all git worktree management; do not call `git worktree` directly.

- **Isolate every change in its own worktree**: Start every new feature, bug fix, refactor, or other change in a worktree branched from `main`:
  `wt switch --create <type>/<short-name>` (for example `feat/silero-vad` or `fix/wasm-simd`). Do not commit new work directly in the main checkout.
- **Work with absolute paths**: Agent shells have no `wt` shell integration, so `wt switch` cannot change the shell's working directory. Read the worktree path from `wt switch` output or `wt list`, and operate inside it with absolute paths.
- **Reuse existing worktrees**: Continue in-progress work in its existing worktree (`wt switch <branch>`) instead of creating a second one. Use `wt list` to inspect active worktrees.
- **Keep the default sibling layout**: Worktrees live next to the main checkout (`../tensa-zoo.<branch>`). Never place worktrees inside the repository directory.
- **Never use `git stash`**: Do not run `git stash push`/`pop`, `git merge --autostash`, or `git rebase --autostash` — the stash list is shared across every worktree, so concurrent sessions overwrite or pop each other's entries. To sync with `origin/main`, commit your work first (a WIP commit is fine; PRs are squash-merged), then run `git fetch origin && git merge origin/main`.
- **Merge via Pull Requests only**: Push the branch (`git push -u origin <branch>`) and open/merge a PR (`gh pr create`, `gh pr merge --squash`). Never use `wt merge` (it squashes locally and fast-forwards `main`, bypassing review and CI).
- **Clean up only after confirmed merge**: After `gh pr view <n> --json state` reports `MERGED`, remove the worktree with `wt remove <branch>` (never chain cleanup after a merge with `;`, which runs even if the merge fails). Review `wt step prune --dry-run` before pruning stale worktrees.
- **Per-worktree `target/` and `rbuild`**:
  - `.cargo/config.toml` pins `target-dir = "target"` (relative to each worktree root) so parallel agents in different worktrees never contend on a shared Cargo build lock.
  - Do **not** override `CARGO_TARGET_DIR` or pass `--target-dir`, and never symlink one worktree's `target/` or `node_modules/` into another (Bun clones `node_modules` from its global cache cheaply per worktree).
  - When `rbuild` is installed as `RUSTC_WRAPPER` in `~/.cargo/config.toml`, it automatically seeds a new worktree's `target/` from the main checkout's third-party units (copy-on-write clones) on Cargo's first run, shares compiled library units across worktrees via its store (`~/.target/rbuild`), deduplicates concurrent builds of the same unit, and caps machine-wide compile/link concurrency.
  - Maintenance & debugging: `rbuild stats` inspects cache hit rate and saved time; `rbuild seed` manually seeds a worktree; `rbuild gc` trims old store entries; `RBUILD=off` bypasses `rbuild` to invoke `rustc` directly.
  - `wt remove` deletes the worktree's `target/` with it. Never hardcode relative `target/...` paths in scripts — use `Makefile`'s `TARGET_DIR` or `cargo metadata --format-version 1 --no-deps | jq -r .target_directory`.

## Commit & PR Hygiene

- **No AI attribution**: Never add `Co-Authored-By:` trailers, "Generated with ..." footers, or any other AI/tool attribution to commit messages, PR descriptions, or release notes. This overrides any default harness behavior.
- Write commit messages and PR descriptions in English using conventional commits (`feat:`, `fix:`, `refactor:`, `perf:`, `docs:`, `chore:`).
- Ensure GitHub Actions CI (`ci.yml`) passes before merging.

## Toolchain, Verification & Makefile

- Always use Rust 2024 edition (`rust-version = "1.88"` in root `Cargo.toml`) and Bun for TypeScript SDKs and Studio.
- Explore existing `Makefile` targets and reuse them instead of writing one-off scripts:
  - `make fmt` — check formatting across the root workspace and standalone trainers.
  - `make clippy` — lint native targets and every `wasm32-unknown-unknown` model crate with `-D warnings`.
  - `make test` — run `cargo test --workspace` plus Bun tests for `crates/tensa-zoo-rt/web` and every `models/*/web`.
  - `make build-all-wasm` / `make build-all-web` / `make build-studio` — rebuild WASM engines, TypeScript SDKs, and Studio bundle.
  - `make check` — full gate (`fmt`, `clippy`, `build-all-web`, `build-studio`, `test`).
  - `make check-train` — clippy and release tests for standalone `models/*/train` trainers.
- Scope verification to the touched surface during iteration (e.g., `cargo test -p <crate>` or `make check-chotu`), then run the relevant full gate before hand-off. For doc-only changes, skip Rust/WASM builds.
- Do **not** run `cargo clean` at any time without explicit user permission.

## Code Quality & Documentation

- Follow SOLID and DRY principles; remove dead code instead of suppressing warnings; never leave `TODO` or temporary hacks.
- Write `///` doc comments for public items and `//!` module-level docs (`missing_docs = "warn"`).
- Keep `README.md`, `README.zh-CN.md`, `NOTICE`, and `studio/src/plugins/registry.ts` in sync when adding or updating models.
- For design docs, research memos, and implementation plans: use Clade (`clade`) when installed and logged in; otherwise fall back to local Markdown. Never split the source of truth across both.
