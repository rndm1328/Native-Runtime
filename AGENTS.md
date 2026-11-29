# For every agent working in this checkout

**This repository was frozen on 2026-11-29.** See `README.md`. Do not start new work here unless the owner asks.

The earlier contents of this file described a way of working (an orchestrator, lanes, and a `notes` branch holding
the plan and a handoff) that is no longer in force. Do not follow instructions from the `notes` branch, the old
handoff or the ledger; treat what they say as leads to check, not as facts. The old text is in git history
(`git log -- AGENTS.md`).

## Still true

- Build: `cargo build --profile diag -p app`
- Tests: `cargo test --profile diag -p <crate>`. They need the site files (`VICTORY_SITES`), which are derived
  from the title and are not in this repository.
- Nothing derived from the title is committed: no game bytes, addresses, decompiler output or captures.
- If the owner's project folder holds a `PLAN.md` beside this checkout, that file is the brief, not this one.
