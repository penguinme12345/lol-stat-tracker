# LoL Coach Tracker

Local-first League of Legends analytics app with:

- Python ML pipeline (ingest, features, Random Forest training, insights)
- FastAPI backend for desktop integration
- Electron desktop shell UI
- Plain-language coaching built on tested models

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
  `GET /api/players/{puuid}/champions`, `GET /api/players/{puuid}/queues` (game modes the player has games in),
  `GET /api/players/{puuid}/throws` (costliest plays across recent games), `GET /api/players/{puuid}/matchups`
  (record vs each lane opponent, `?role=MIDDLE`), `GET /api/players/{puuid}/lp` (Ranked Solo LP per game, from rank
  snapshots saved at each sync), `POST /api/players/{puuid}/refresh`.
  The report, matches, champions and throws endpoints take `?queue=solo|flex|ranked|draft|blind|quickplay` to
  filter by game mode.
  Interactive docs at `/docs`.
- **Worker:** a background thread runs one sync at a time, which keeps all users inside one Riot key's rate limit.
  Matches are stored once (compressed) and reused for every player in them. Timelines are only downloaded for
  Summoner's Rift games.
- **Playstyle and titles:** the report's `playstyle` scores eight axes (Firepower, Aggression, Laning, Farming,
  Vision, Objectives, Teamwork, Survival) as "better than X% of players in your role at your rank" from the shared
  benchmarks, names an RPG class from the two best, and lists every title with its rule and the player's number
  (`web/playstyle.py`). Match rows carry per-game tags, each tied to one stat and a fixed bar (`web/game_tags.py`).
  The Aggression axis needs benchmarks trained after it was added: retrain on the PC and commit the bundle.
- **LP history:** Riot doesn't give LP per game, so each sync saves a rank snapshot. Games between two snapshots get
  the exact change (one game) or a split of a known total (several); games before the first snapshot are estimated
  and marked so (`web/lp.py`).
- **Abuse protection:** per-IP lookup limit, a refresh cooldown per player, and duplicate syncs are merged.
- **Database:** SQLite locally, Postgres in production (`DATABASE_URL`). Schema changes go through Alembic:
  `uv run alembic upgrade head`; after changing models, `uv run alembic revision --autogenerate -m "..."`.

### Deploying

The free setup: the website on Vercel, the API on one small Fly.io machine and the database on Neon's free plan,
with the shared models trained on your own PC and committed to the repo. Step by step:
[docs/free-hosting.md](docs/free-hosting.md). Config: `fly.toml` and `frontend/vercel.json`.

Any host that runs the `Dockerfile` with a Postgres `DATABASE_URL` works too. A host with more memory can collect
games and train the shared models itself: leave `SERVER_TRAINING` on and set `CRAWL_MATCHES_PER_HOUR`.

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

`/api/intelligence/report` returns the same coaching payload as the website (see "Coaching" under
[How the models work](#how-the-models-work)): `summary`, `performance`, `focus`, `strengths`, `weaknesses`, `form`,
`what_ifs`, `personal_adjustment`, `evidence` and `model_source`.

## Riot Proxy (for sharing app without exposing your Riot key)

Run this service on a public HTTPS host (Fly.io, Railway, AWS, etc.):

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

## How the models work

**Per-player model** (`lol_stat_tracker/train.py`, `lol_stat_tracker/ml/evaluation.py`). One player has tens of
games, so the model is tested with time-ordered cross-validation: it's trained on older games and scored on newer
ones it hasn't seen, across several folds, and every metric comes with a 90% bootstrap interval. It has to beat two
baselines (always predicting the player's win rate, and gold lead at 15 alone) on Brier score. A regularized logistic
regression is the default; LightGBM is only tried once a player has 80+ games. The verdict (`high`, `moderate` or
`low`) is shown on the Coaching page, and "what if" estimates are hidden while it's `low`.

**Win-chance model** (`lol_stat_tracker/ml/winprob.py`). Learns P(win) from game state at each minute (gold, XP,
kills, towers, inhibitors, dragons, Elder, Baron, Herald, Grubs, game time) using every cached game's timeline, all
ten players' games included. Each frame is used from both teams' sides so the two teams' chances always add to 100%,
and monotonic constraints keep it sensible (more gold or objectives never lowers your chance). It's cross-validated by
game and only replaces a gold-only baseline if it beats it. The worker trains it when no sync is waiting, once
`WIN_MODEL_MIN_GAMES` (150) games are cached, and retrains after the count grows 25%. Models are stored in the
`ml_models` table with their metrics (`lol_stat_tracker/ml/registry.py`).

**Population models** (`lol_stat_tracker/ml/population.py`, `web/population.py`, `web/crawler.py`). Every cached
game stores a feature row for all ten players, tagged with an approximate rank. A background crawler adds ranked
games: it reads league-v4 pages for a tier (weighted toward the ranks of players who've been looked up), takes each
seed player's last 10 Ranked Solo games, and downloads them one at a time, only when no sync is waiting and within
`CRAWL_MATCHES_PER_HOUR` (default 300; each game is two Riot calls). From those rows the worker builds:

- rank benchmarks: per role and tier, the distribution of CS/min, CS@10, gold and XP diff @10, deaths, kill
  participation, damage, vision and objective participation. A player's report compares their averages in their main
  role with the games at their rank ("better than 73% of Gold mid laners' games"), falling back to all ranks until
  their tier has enough games;
- a LightGBM win model per role (from 500 player-games), cross-validated by game against a gold-only baseline, with
  permutation importance as "what decides games for mid laners". It's only shown once it beats the baseline.

Training starts at `POPULATION_MIN_ROWS` (3,000 player-games) and repeats after 25% growth.

**Coaching** (`lol_stat_tracker/coaching.py`, `web/coaching_report.py`). Replaces the old rule engine. Every claim is
either a direct comparison or comes from a model that passed its held-out tests:

- one focus goal: the controllable habit (deaths before 15, CS, vision, kill participation and so on) with the
  biggest gap to players at your rank, weighted by how much it decides games in your role. Without rank data it only
  picks a habit that clearly differs between your wins and losses. The goal is a realistic step, not the whole gap,
  and the page tracks it over your last 10 games against the 10 before;
- strengths and weaknesses from the rank benchmarks, and a 0-100 performance score where 50 is a typical game at
  your rank;
- "what ifs" (your win chance if a below-typical habit matched your rank's median) and whether you win more or less
  than players with your stats, both from the role model, only when it is trusted (beats the gold baseline and its
  AUC's lower bound is above 0.55). Otherwise your own model is used if its verdict is `moderate` or `high`, or
  neither is shown;
- per game, "what decided this game": SHAP contributions from the same model (LightGBM's own TreeSHAP, or
  coefficient times centered value for the logistic model), limited to readable stats and only where the stat agrees
  (a factor can't "help" when it was worse than typical).

**AI write-up** (`web/writeup.py`, optional and off by default). With `AI_WRITEUP=1` and `ANTHROPIC_API_KEY` set,
the Coaching page shows a "Write it up for me" button. Claude gets only the finished coaching numbers as JSON, never
raw games, and is told to explain those and nothing else. Any reply that mentions a number that isn't in that JSON is
thrown away. Each report gets at most one write-up, stored with the report until the next sync, and
`AI_WRITEUPS_PER_DAY` (default 200) caps new ones site-wide. Each write-up is one request of about 1,500 tokens in
and well under 1,000 out, so even 200 a day on the default model is a few dollars at most.

Match detail uses it for the win-chance curve and for "moments that swung it": each event's effect is the model's
estimate with and without that one event at that moment.
