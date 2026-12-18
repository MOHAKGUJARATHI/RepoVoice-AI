# ai-service

## Run

```bash
uv run uvicorn app.main:app --port 8000
```

## Lint

```bash
uv run ruff check .
uv run pyright
```

## Test

```bash
uv run pytest -q
```
