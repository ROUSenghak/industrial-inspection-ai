# CLAUDE.md

All project instructions live in AGENTS.md (shared by every agent) and the current state in MEMORY.md. Both are imported here; edit them, not this file.

@AGENTS.md
@MEMORY.md

## Claude Code specifics

- Shell `cd` and env vars don't persist between Bash calls: prefix commands with `source scripts/env.sh &&` and run from the repo root.
- If `.venv` is a dangling symlink, the container was restarted: run `bash scripts/setup_env.sh` (about 1 minute) before anything else.
- Keep project facts in the repo files above, not in Claude's personal memory, so other agents and sessions see them.
