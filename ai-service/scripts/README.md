# ai-service scripts

## Lobby Replay Mode (`DEV_BUILD_REPLAY_DIR`)

When `DEV_TOKEN_ENDPOINT=true` and `DEV_BUILD_REPLAY_DIR` points to a local directory,
dev build jobs submitted with `replay=true` load saved claims and node drafts from disk
and run the full build pipeline with **zero LLM calls**.

Expected filenames inside `DEV_BUILD_REPLAY_DIR`:

- `drafts_github.json` — used when `repo_url` is provided.
- `drafts_resume_only.json` — used when no `repo_url` is provided.

Create them with `scripts/graph_build.py --save-drafts`:

```powershell
# GitHub mode drafts
uv run python scripts/graph_build.py --resume path/to/resume.pdf --repo https://github.com/owner/repo --save-drafts probe_results/drafts_github.json

# Resume-only mode drafts
uv run python scripts/graph_build.py --resume path/to/resume.pdf --save-drafts probe_results/drafts_resume_only.json
```

Each file contains `{"claims": {...}, "drafts": {"<plan_id>": {...}}}`.
Then set `DEV_BUILD_REPLAY_DIR=probe_results` (never commit real resumes or saved drafts).

## Probe a running lobby API

```powershell
uv run python scripts/job_probe.py --resume path/to/resume.pdf --replay
uv run python scripts/job_probe.py --resume path/to/resume.pdf --repo https://github.com/owner/repo --replay --create-session
```
