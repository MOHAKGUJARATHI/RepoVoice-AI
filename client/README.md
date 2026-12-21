# client

## Run

```bash
pnpm dev
```

### Dev Voice Console (with `ai-service`)

1. Start `ai-service` with the localhost-only dev token endpoint enabled (process env only; never commit `.env`):

```powershell
cd ..\ai-service
$env:DEV_TOKEN_ENDPOINT="true"
uv run uvicorn app.main:app --port 8000
```

2. In a second terminal, start the client dev server on `http://localhost:5173`:

```bash
cd client
pnpm dev
```

3. Open `http://localhost:5173`, put on **headphones** (recommended to prevent speaker echo from triggering false barge-in; browser `echoCancellation`, `noiseSuppression`, and `autoGainControl` are forced on), and click **Start**.

## Lint

```bash
pnpm lint
pnpm typecheck
```

## Test

```bash
pnpm test
```

## Build

```bash
pnpm build
```
