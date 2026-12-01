# CLAUDE.md

Guidance for Claude Code when working in this repository.

Read [AGENTS.md](AGENTS.md) first: it is the single source of truth for project status, architecture, build/test
commands, clean-room asset rules, and git hygiene. `LANES.md` is retired upstream history and is not in force.

## Notes for Claude Code

- Local Claude Code tooling (`.claude/` agents, commands, skills, and `.mcp.json`) is excluded via
  `.git/info/exclude`. Never stage or commit it.
- Reverse-engineering tasks that inspect the binary go through the `ghidra-re` subagent (`/re-handoff`) and
  `ghidra-mcp` (`/ghidra-mcp`); keep all decompiler output, addresses, offsets, byte patterns, and any proprietary
  console SDK / development kit material or mentions out of this repo.
