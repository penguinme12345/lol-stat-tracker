# Hosting the demo for free: Vercel, Fly.io and Neon

| Piece | Where | Cost |
|---|---|---|
| Website (React) | Vercel, Hobby plan | free |
| API and sync worker (FastAPI) | Fly.io, one `shared-cpu-1x` machine with 512 MB | a few dollars a month at most if it ran all month; it sleeps when idle |
| Database (Postgres) | Neon, Free plan | free (0.5 GB of storage) |
| Shared models | trained on your PC, committed to the repo | free |

The server never collects games in the background or trains the shared models: that's what your PC does (step 5).
It only syncs the players people look up and trains each player's small personal model. Check each provider's
pricing page before you start, since free allowances change.

You'll need: a GitHub account with this repo, a Riot API key from <https://developer.riotgames.com>, and
`flyctl` ([install](https://fly.io/docs/flyctl/install/)). Fly asks for a card when you sign up.

## 1. Neon: the database

1. Sign up at <https://neon.tech> and create a project (pick the region closest to your Fly region, e.g. US East).
2. On the project dashboard, click **Connect** and copy the connection string. It looks like
   `postgresql://user:password@ep-something.us-east-2.aws.neon.tech/neondb?sslmode=require`.

Keep it private: it's the database password. The tables are created automatically on the first deploy.

## 2. Fly.io: the API

From the repo folder:

```bash
fly auth login
# Pick a unique name and put it in fly.toml's `app = "..."` line, then create the app without deploying:
fly apps create your-app-name
fly secrets set \
  RIOT_API_KEY="RGAPI-..." \
  DATABASE_URL="postgresql://...neon.tech/neondb?sslmode=require"
fly deploy --ha=false
```

`--ha=false` keeps it to one machine, which the app needs (one sync worker per Riot key). Check it's up:
`https://your-app-name.fly.dev/health` should say `{"status":"ok"}`.

The machine stops when nobody has used the site for a few minutes and starts again on the next request, so the
first page load after a quiet spell takes a few seconds.

## 3. Vercel: the website

1. Sign up at <https://vercel.com> with GitHub and **Add New → Project**, then import this repo.
2. Set **Root Directory** to `frontend`. The build settings come from `frontend/vercel.json`.
3. Under **Environment Variables**, add `VITE_API_URL` = `https://your-app-name.fly.dev`.
4. Deploy. Vercel gives you a link like `https://your-project.vercel.app`.

## 4. Let the website talk to the API

The API only accepts browser requests from sites you list:

```bash
fly secrets set ALLOWED_ORIGINS="https://your-project.vercel.app"
```

Setting a secret restarts the app. Open your Vercel link and look up a Riot ID.

## 5. Train the shared models on your PC

The win-chance chart, "You vs. players at your rank" and the rank-based coaching come from models trained on many
ranked games. Collect and train them locally, then ship the result:

```bash
uv sync
# RIOT_API_KEY must be in .env or your shell.
uv run python -m lol_stat_tracker.pc collect --server na1 --games 2000   # Ctrl+C anytime; run again to resume
uv run python -m lol_stat_tracker.pc train
uv run python -m lol_stat_tracker.pc export
git add lol_stat_tracker/web/published_models && git commit -m "Update shared models" && git push
fly deploy --ha=false
```

- `collect` stays under Riot's limits by itself. Each game is two Riot calls, and a development key allows about
  100 calls every 2 minutes, so 2,000 games take roughly an hour and a half. If people are using the live site on
  the same key at the same time, lower `--per-hour` (default 1,200) to leave them room.
- `train` prints each model's score on games it hadn't seen. A role model only drives advice once it beats the
  gold-lead baseline and its AUC's lower bound is above 0.55; the others still ship but stay switched off. Each
  role model needs 500 player-games, so about 1,000 ranked games is the minimum, and more is better.
- The games are kept in `data/pc.db` (not committed), so later runs add to them.

## Keeping it inside the free plans

- **Neon's 0.5 GB:** each synced game takes very roughly 50 KB (match plus timeline, compressed; an estimate), so several thousand games
  fit. `SYNC_MATCH_COUNT` in `fly.toml` (30) sets how many games each lookup downloads.
- **Fly:** keep one machine (`fly scale count 1`), the 512 MB size and auto-stop. `fly status` shows what's running.
- **Riot:** a development key expires every 24 hours. Update it with `fly secrets set RIOT_API_KEY=...` (and in
  `.env` for your PC). For a public release, apply for a Production key with the site's link; the privacy page Riot
  asks for is at `/legal`.

## Optional: the AI coach's note

Off by default. To turn it on: `fly secrets set AI_WRITEUP=1 ANTHROPIC_API_KEY=sk-ant-...`. It's one paid API
call per report, capped by `AI_WRITEUPS_PER_DAY` (200).


## Swapping the Riot key

A development key expires every 24 hours. To put a fresh one on the live site, copy it from
[developer.riotgames.com](https://developer.riotgames.com) and run, from the repo root:

```powershell
.\scripts\set-riot-key.ps1 RGAPI-your-new-key
```

(On macOS or Linux: `fly secrets set RIOT_API_KEY=RGAPI-your-new-key`.) Fly restarts the app with the new key; no
deploy is needed.

Riot encrypts player IDs per app. A fresh key from the same app keeps everyone's IDs, but if a key comes from a
different app (for example the production key), saved players' old IDs stop working. The site handles that on its
own: the next "Update games" looks the player up again by Riot ID, moves them to the new ID and downloads their games
again. Nothing needs doing by hand.
