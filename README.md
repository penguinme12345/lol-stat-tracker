# LoL Coach Tracker

Local-first League of Legends analytics app with:

- Python ML pipeline (ingest, features, Random Forest training, insights)
- FastAPI backend for desktop integration
- Electron desktop shell UI
- Timeline-aware contextual coaching intelligence

> **Status:** being overhauled into a hosted website (see [Website](#website) below). The CLI and desktop app still work in the meantime.

## Website

`lol_stat_tracker/web/` is the hosted, multi-player version. Anyone enters a Riot ID and server; the backend
downloads their recent games in the background, caches them in a database shared by all players, and builds a
coaching report when the sync finishes.

Run it locally (SQLite, no setup):

```bash
cp .env.example .env            # set RIOT_API_KEY
uv run uvicorn lol_stat_tracker.web.app:app --reload     # API on :8000
cd frontend && npm install && npm run dev                # UI on http://localhost:5173 (proxies /api to :8000)
```

`npm run build` writes the UI into `lol_stat_tracker/web/ui/`, which FastAPI then serves at `/` (the Docker
image does this automatically).

### Frontend

`frontend/` is a React 19 + TypeScript + Vite + Tailwind app with TanStack Query and Recharts. Pages: search,
player overview, match history (filterable), match detail (gold/XP/CS vs lane opponent with kills, deaths and
objectives marked, team gold lead, scoreboard), trends, champion pool and coaching. Champion and item images come
from Riot's Data Dragon CDN. Checks: `npx tsc -b`, `npx vitest run`.

How it works:

- **API:** `POST /api/players` (lookup + queue sync), `GET /api/jobs/{id}` (progress, queue position),
  `GET /api/players/{puuid}/report`, `GET /api/players/{puuid}/matches`, `GET /api/players/{puuid}/matches/{match_id}`,
  `GET /api/players/{puuid}/champions`, `POST /api/players/{puuid}/refresh`.
  Interactive docs at `/docs`.
- **Worker:** a background thread runs one sync at a time, which keeps all users inside one Riot key's rate limit.
  Matches are stored once (compressed) and reused for every player in them. Timelines are only downloaded for
  Summoner's Rift games.
- **Abuse protection:** per-IP lookup limit, a refresh cooldown per player, and duplicate syncs are merged.
- **Database:** SQLite locally, Postgres in production (`DATABASE_URL`). Schema changes go through Alembic:
  `uv run alembic upgrade head`; after changing models, `uv run alembic revision --autogenerate -m "..."`.

### Deploying

The repo includes a `Dockerfile` and a Render Blueprint (`render.yaml`): one web service plus one Postgres database,
about $13/month on Render's smallest paid plans. A free web plan won't work because it sleeps and stops the sync
worker.

1. In Render: **New → Blueprint**, pick this repository.
2. Set `RIOT_API_KEY` on the web service.
3. Deploy. Migrations run automatically on start.

Any host that runs a Docker image with a Postgres `DATABASE_URL` works the same way (Fly.io, Railway, etc.).

**Riot key:** a development key expires every 24 hours, so it's only for testing. A public site needs a
Production key: register the product on the Riot developer portal once the site is deployed, since Riot reviews a
working prototype. The site already shows Riot's required legal notice and a privacy page (`/legal`).

## Python Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync               # install runtime + dev dependencies into .venv
uv run pytest         # run tests
uv run ruff check .   # lint
```

(`pip install -r requirements.txt` still works for runtime-only installs.)

Copy `.env.example` to `.env` and set:

- `RIOT_API_KEY` (required only for direct Riot mode)
- `TRACKER_PUUID` (optional; only needed if automatic inference picks the wrong player)
- `RIOT_PROXY_URL` (optional; if set, app uses proxy instead of direct Riot calls)
- `RIOT_PROXY_ACCESS_TOKEN` (required when `RIOT_PROXY_URL` is set)

## CLI Usage

```bash
python main.py ingest --game-name "<gameName>" --tag-line "<tagLine>" --region na1 --count 100
python main.py build-dataset
python main.py train
python main.py report
```

`ingest` fetches and caches match and timeline payloads. `--region` takes a server (`na1`, `euw1`, `kr`, `oc1`, ...) or a routing region (`americas`, `europe`, `asia`, `sea`). Counts above 100 are paged automatically.

Only Summoner's Rift games (Ranked Solo/Flex, Draft, Blind, Quickplay, Swiftplay) are used for training. ARAM, Arena, other modes and remakes are skipped.

## FastAPI Backend

Run backend:

```bash
python main.py serve-api --host 127.0.0.1 --port 8000
```

Endpoints:

- `GET /health`
- `POST /sync`
- `POST /build`
- `POST /train`
- `GET /api/intelligence/report`

`/sync` request body example:

```json
{
  "game_name": "Username",
  "tag_line": "NA1",
  "region": "na1",
  "count": 100
}
```

`/api/intelligence/report` response shape:

```json
{
  "performance_index": 72,
  "confidence": "High",
  "win_probability_last_game": 0.64,
  "focus_goal": "Keep deaths ≤ 3",
  "top_improvements": [
    "Keep deaths ≤ 3 (Estimated +17% win chance)",
    "Target gold/min ≥ 420 (Estimated +9% win chance)",
    "Target damage/min ≥ 550 (Estimated +6% win chance)"
  ],
  "weekly_trend": "Your performance improved 8% this week.",
  "ai_feedback": "..."
}
```

## Riot Proxy (for sharing app without exposing your Riot key)

Run this service on a public HTTPS host (Render/Fly.io/Railway/AWS):

```bash
uvicorn lol_stat_tracker.proxy_server:app --host 0.0.0.0 --port 8080
```

Set proxy server environment variables:

- `RIOT_API_KEY` = your Riot key (server-only)
- `DEMO_ACCESS_TOKEN` = shared access token expected from desktop app

Set desktop/backend runtime environment variables (client side):

- `RIOT_PROXY_URL` = your proxy base URL (for example, `https://your-proxy.example.com`)
- `RIOT_PROXY_ACCESS_TOKEN` = same token as `DEMO_ACCESS_TOKEN`

Security notes:

- Proxy never returns Riot API key.
- Proxy requires `Authorization: Bearer <token>`.
- Proxy applies simple IP rate limiting. Set `TRUST_PROXY_HEADERS=1` when it runs behind a load balancer.
- Proxy only forwards to known Riot regions and validates match ids and PUUIDs.
- Keep `RIOT_API_KEY` only on server, never in installer or repo.

## Electron Desktop Shell

From `desktop/`:

```bash
npm install
npm start
```

The Electron app starts a local backend (`uvicorn`) and opens a desktop UI for sync/build/train/report actions.

## Build a Downloadable Windows App (.exe)

Prerequisite on target laptop: Python 3.11+ installed and available on PATH.

On first launch, the app automatically creates a local virtual environment and installs backend Python dependencies. This may take up to a minute.

From `desktop/`:

```bash
npm install
npm run dist:win
```

Installer outputs are written to `desktop/dist/` (NSIS installer + portable `.exe`).

After installing on a laptop, create this file for your API key:

- `%APPDATA%/LoL Coach Tracker/runtime/.env`

Contents:

```env
RIOT_API_KEY=RGAPI-...
```

## Output Artifacts

- Raw matches: `data/raw/matches/*.json`
- Raw timelines: `data/raw/timelines/*.json`
- Manifest: `data/raw/manifest.json`
- Processed dataset: `data/processed/matches.csv`
- Models: `models/win_primary.pkl` (LightGBM), `models/win_rf_baseline.pkl`, `models/win_early.pkl`
- Metrics: `models/win_rf_metrics.json`, `models/win_early_metrics.json`
- Reports:
  - `reports/last_game_report.md`
  - `reports/weekly_summary.md`

## Intelligence Notes (v2)

- Performance index uses context-aware filtering (`champion+role`, fallback `role`, fallback global).
- Index uses rolling 20-game values to reduce volatility.
- Coaching targets use win-percentile thresholds (60th for increase, 40th for decrease) instead of simple win means.
- Win-state analytics include lead conversion, comeback rate, throw rate, and snowball strength.

## Intelligence Notes (v4 in progress)

- Primary post-game explainer now trains as LightGBM with a Random Forest baseline agreement signal.
- Early outlook model uses leakage-safe features focused on pre-15 minute information.
- Context hierarchy is stricter: champion+role (>=25), role (>=40), else global.
- Intelligence payload now includes counterfactual win-rate deltas, contribution percentages, and behavioral dimension scores.
