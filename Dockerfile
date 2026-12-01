# Hosted web app: React UI built in a Node stage, served by FastAPI + background sync worker in one process.

FROM node:22-slim AS ui
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json frontend/.npmrc ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.11.32

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/.venv PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY lol_stat_tracker ./lol_stat_tracker
COPY --from=ui /lol_stat_tracker/web/ui ./lol_stat_tracker/web/ui
COPY migrations ./migrations
COPY alembic.ini ./

RUN useradd --create-home app && mkdir -p /app/data && chown -R app /app/data
USER app

ENV PORT=8000 TRUST_PROXY_HEADERS=1
EXPOSE 8000

# One process on purpose: the sync worker thread lives in it, and Riot rate limits are per key.
CMD ["sh", "-c", "alembic upgrade head && uvicorn lol_stat_tracker.web.app:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
