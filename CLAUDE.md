# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Read `AGENTS.md` first: it is the current contribution contract (branches, pull requests, what never enters the
repository). `LANES.md` holds the older in-house lane rules; it still names `main`, `lane/<x>` branches and
`scratch\port\` paths, so where it disagrees with `AGENTS.md`, `AGENTS.md` wins.

## What this is
A Rust workspace that runs a console game's own x86-64 executable on Windows. `host` maps the exe, binds its
imports to our answers, applies hash-checked patches and calls its entry point; the other crates answer the
console's platform APIs and its Direct3D 12 with PC code. The plan, handoff and facts about the exe live on the
orphan branch `notes` (`git worktree add ../notes notes`), not in the code tree.

## Commands
- Build: `cargo build --profile diag -p app` (add `--offline` once the `windows` crate is cached). Produces two
  binaries: `victory-native` (the game runner) and `victory-prebuild` (builds recorded `<run>.pipelines.tsv`
  descriptions into the pipeline-library cache before a run).
- Required test gate: `cargo test --profile diag -p gfx 2>&1 | grep "^test result"` must read `ok`.
- Other crates: `cargo test --profile diag -p <crate>`; one test: `cargo test --profile diag -p gfx <name_substring>`
  (add `-- --exact` for an exact path, `--nocapture` to see `host::log!` output on stderr).
- Check everything: `cargo check --workspace --offline`.
- Tests run on the CPU or the software renderer (WARP); none need the game. Long tests, corpus runs and censuses
  should run at idle priority (see `LANES.md`, "Heavy jobs").
- No `cargo fmt` over the tree. No lint config exists.
- `diag` profile = release + debug symbols + debug assertions + overflow checks; it is the profile runs and tests use.

## Architecture
- **Seam (`host`)**: owns the log (`host::log!`), `host::stub!` (not yet written, game survives),
  `host::stop!` (not yet written, game cannot go on), `host::Counter`, `host::paths`, the PE mapper and the import
  binder. Each platform crate exposes `pub fn exports() -> host::Exports` (a static table of
  `Export { dll, name, addr }`); `crates/app/src/main.rs` only collects those tables and calls `host::run`.
  Never answer an import with a silent zero or a silent success: stub, stop, or count.
- **Dependency order** (no other edges without the orchestrator):
  `host` <- `mem` <- `gfx` <- `stream`, `rt`; `shader` depends on `host` only; `gfx` may use `shader`;
  `stream` and `rt` may use `mem`. A lower crate that needs something from a higher one receives it as a value
  at a call (e.g. `gfx` hands `mem` the real device).
- **Crates**: `sys` (runtime, tasks/async, users, saves, store, input, audio, speech, net), `mem` (console memory
  model, residency, budgets, rings), `gfx` (the console's D3D12 answered with PC D3D12: lists, roots, views,
  states, pipelines, present), `shader` (console shader containers: ISA, lifting, DXIL/root signatures, cache),
  `xlate` (the conversion engine: console shader containers to DXIL; GPL-3 code from an open-source project,
  edition 2024, used by `gfx` for programs missing from the offline cache), `rt` (ray tracing), `stream`
  (DirectStorage, texture formats/swizzle, Bink video).
- **Outside the tree** (`host/src/paths.rs`): the default root is defined there, each overridable
  by env var: `VICTORY_GAME` / `VICTORY_EXE` (the owner's dump), `VICTORY_SITES` (game-derived patch sites and
  tables, one file per crate, loaded at run time), `VICTORY_LOGS`, `VICTORY_CACHE`, `VICTORY_STORAGE`,
  `VICTORY_MODS`. Many other `VICTORY_*` switches exist; a slower fallback path is only ever a named `...=0`
  switch, never the default.

## Rules that shape every change
- No game addresses, offsets, bytes, byte patterns, shaders or decompiler output anywhere in git (code,
  comments, tests, commit messages). Game-derived data goes in the sites files on `notes`; code cites a ledger
  id as `// exe: X-123`. Import names, DLL names, interface slot numbers/argument layouts and documented format
  constants are allowed.
- Any claim about what the game expects needs a ledger id (`exe\LEDGER.md` on `notes`) or the place in the exe
  it was read.
- Fix a class of fault at the one place all such calls pass, with a test. No timeouts, skips or "carry on" hacks.
- Only dependency allowed is `windows` (see `[workspace.dependencies]`; `sys` also uses `windows-sys`). Ask before
  adding any. Vendor C interfaces come from bindings generated from the vendor header plus a layout test, never
  hand-typed structs.
- Do not launch the game or use the GPU; only the orchestrator does. If a change needs a run, say exactly which
  log lines to read.
- Branch from `orch` as `ext/<name>/<topic>` and open a PR against `orch`; never push to `orch` or `notes`.
