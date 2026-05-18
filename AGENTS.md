# AGENTS

## Current Repo State (verified)
- Repository currently contains only two empty directories: `input_files/` and `output_files/`.
- No build/test/lint/typecheck/config manifests are present at root (no `README*`, package manager files, CI workflows, or instruction files).

## Working Conventions For Agents
- Treat this as a data/workspace repo until code or tooling is added.
- Put source assets in `input_files/` and generated results in `output_files/` unless new repo docs/config later define a different flow.
- Do not invent project commands (`npm`, `pytest`, `make`, etc.) in this repo until corresponding config files exist.

## When Repo Evolves
- Re-scan root configs and this file before starting work; update `AGENTS.md` once real tooling/entrypoints are added.
