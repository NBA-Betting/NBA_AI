# AGENTS.md — NBA AI

Single source of truth for any LLM agent (Claude Code, Pi, Codex) working in this repo.
`CLAUDE.md` only imports this file. Keep it under 200 lines; move domain detail to
`.claude/rules/*.md` with a `paths:` frontmatter so it lazy-loads.

## Project in one paragraph

Python 3.11+ system that predicts NBA spreads and winners. Three layers:
data collection (`src/database_updater/`, NBA API / ESPN / Covers → SQLite),
prediction engines (`src/predictions/`, `src/pipeline/`, `src/forecast_*`, models in `models/`),
and a Flask web app (`src/web_app/`, `start_app.py`) with `/dashboard`, `/config`, `/forecast`.
Feature work is tracked in `odd/tasks/<feature>.md`; design notes live in `docs/`.

## Commands that must work on the first try

```bash
source venv/bin/activate                    # always use the project venv
pip install -r requirements.txt
python start_app.py [--port 5001]           # web app on 127.0.0.1 only
python -m src.pipeline.orchestrator --mode=full --season=Current   # slow: network + rate limits
rtk pytest                                  # full suite (compact output)
rtk pytest -m "not slow and not integration"  # fast loop
rtk pytest tests/test_<area>.py -k <name>   # focused test
```

Markers (`pytest.ini`): `slow`, `integration` (needs the DB), `unit` (no external deps).
Browser E2E tests: `tests/test_*_browser_e2e.py` (Playwright).

## Hard rules

- Never read, print or edit `.env` / `.env.*`. Config comes from `config.yaml` + env vars.
- Never commit `data/`, `models/phase3/`, `models/phase5/`, `checkpoints/`, `results/`,
  `.forecast_jobs/`, `logs/`, or database dumps (`*.sqlite*`). They are gitignored on purpose.
- Never run destructive SQL, migrations or bulk deletes against `data/*.sqlite` without an
  explicit request and a backup (`scripts/backup_full_db.py`).
- Do not trigger the full pipeline, backfills or training scripts unless asked: they hit
  external APIs with rate limits or need a GPU / the 28 GB full DB.
- Keep the web server on loopback. Config API actions use a fixed allowlist; never add
  endpoints that accept commands, model paths or DB paths.
- Push, PR and merge are always the human's decision.

## Workflow (Research → Plan → Execute → Review → Ship)

1. **Explore first** (CodeGraph, see below). Read only what you will change and its helpers.
2. **Plan** for anything non-trivial: state the change, files, and checks before editing.
   Ask when a product or modeling decision is open; do not guess.
3. **Test first** for behavior changes: RED → GREEN → refactor. One test per rule,
   asserted through the public interface (API, CLI, web route), not internal storage.
4. **Small diffs**: commit in reviewable slices (~400 changed lines max) with
   Conventional Commits (`feat(forecast): …`, `fix(config): …`), tests and docs together.
5. **Verify before claiming done**: run the focused tests, then the fast suite. Report any
   skipped or failing check explicitly. Update `README.md` / `docs/` when user-visible
   behavior, commands or options change.
6. **Large work** (multi-session): create `odd/tasks/<feature>.md` with Specs, Tasks, Log.

Context hygiene: one task per session, compact with a focus hint before auto-compaction,
and push broad exploration into a subagent so only the conclusion returns.

## Code conventions

- Follow the surrounding module's style; reuse helpers in `src/utils.py`,
  `src/database.py`, `src/config.py`, `src/logging_config.py` before writing new ones.
- No new dependency for a few lines of code. Add real ones to `requirements.txt`.
- Predictions must be point-in-time: never leak data after the game's tip-off
  (see `tests/test_as_of.py`). Training cutoffs are exclusive.
- English for code, comments, commits and docs.

## Token-efficiency stack — when to use each tool

One optimizer per operation. Never stack two on the same output.

| Situation | Tool | How |
|---|---|---|
| Noisy shell command (git, pytest, lint, pip, docker) | **RTK** | prefix with `rtk` |
| Structural code question (where, who calls, impact) | **CodeGraph** | `codegraph_*` tools |
| Large text already in hand you may need later | **Headroom** | compress → keep hash → retrieve |
| Agent's own chat replies | **Caveman** | terse prose style |

### RTK — shell output compression

Use **by default** for any command whose output is long and only partly relevant:
`rtk git status|diff|log`, `rtk pytest`, `rtk pip list`, `rtk ruff check`, `rtk grep`,
`rtk ls`, `rtk docker ps`, `rtk log logs/<file>.log`. Unsure? `rtk rewrite "<cmd>"`.

Do **not** use RTK when exact output matters: reading a file you will edit (use the
read tool), security/audit evidence, exact stderr/exit codes for debugging, or
when a test's raw output is the evidence being reported. Then run raw or `rtk proxy <cmd>`.

### CodeGraph — structural navigation

The index lives in `.codegraph/` (local, gitignored; auto-syncs). Use **before** grep/read
for: architecture questions, "where is X defined", call flows, "what breaks if I change X".

- Broad question → `codegraph_explore`; symbol by name → `codegraph_search`;
  known symbol → `codegraph_node`; impact before a refactor or bug fix →
  `codegraph_callers` / `codegraph_impact`.
- Fall back to grep/read only for literal text (config keys, SQL strings, templates,
  YAML) or when CodeGraph returns nothing.
- Missing index: `codegraph init .` once; stale after big rebases: `codegraph sync .`.

### Headroom — context compression

Use when a **large** blob (> ~200 lines: logs from `logs/`, pipeline output, DB query
dumps, training metrics, long JSON) must enter context but is not needed word-for-word now.
`headroom_compress` → keep the hash in your notes → `headroom_retrieve` when the
detail is needed again. Skip it for small outputs (it reports `router: noop`), for code
you are about to edit, and for anything already compressed by RTK.

### Caveman — reply style

Applies only to the agent's conversational replies: no filler, no hedging, no
pleasantries; complete sentences, exact technical terms, 2–4 sentences when possible.

- **Never** applies to code, comments, commit messages, docs, tests or this file.
- **Drop it** (write fully) for security warnings, confirmations of irreversible actions
  (DB writes, deletes, force-push), and when the user is confused or asks for an
  explanation. Resume afterwards.
- User toggles: "stop caveman" / "normal mode".

## Memory and handoff

- Durable decisions, root causes and gotchas → Engram (`mem_save`, project scope) when
  available. Not routine progress.
- Ending a long session: write a short handoff (goal, done, next, files) so a fresh
  session can resume from it plus `git diff`.

## Gotchas

- `start_app.py` owns the worker and scheduler; creating the Flask app alone does not.
- Forecast jobs run serially and are durable; shutdown waits for the running job.
- Phase3 needs CUDA; Phase5/Phase3 need the full DB. Tests must not require either.
- Keep `data/phase3_cache/player_mapping.json`: Phase3 embeddings depend on it.
- Port 5000 may be taken (macOS AirPlay) → `--port 5001`.
