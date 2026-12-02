"""Environment-driven settings for the hosted web app."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from lol_stat_tracker.config import BASE_DIR


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        return f"sqlite:///{BASE_DIR / 'data' / 'web.db'}"
    # Hosts like Render and Heroku hand out postgres:// URLs; SQLAlchemy wants an explicit driver.
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url.removeprefix("postgres://")
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url.removeprefix("postgresql://")
    return url


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=_database_url)
    riot_api_key: str = field(default_factory=lambda: os.getenv("RIOT_API_KEY", "").strip())
    # Games fetched per sync. Kept modest because every user shares one Riot key's rate limit.
    sync_match_count: int = field(default_factory=lambda: _int("SYNC_MATCH_COUNT", 50))
    refresh_cooldown_seconds: int = field(default_factory=lambda: _int("REFRESH_COOLDOWN_SECONDS", 120))
    lookups_per_ip_per_minute: int = field(default_factory=lambda: _int("LOOKUPS_PER_IP_PER_MINUTE", 10))
    run_worker: bool = field(default_factory=lambda: os.getenv("RUN_WORKER", "1").strip() not in {"0", "false", "no"})
    # Number of reverse proxies in front of the app (Render, Fly, Railway: 1). 0 = use the socket address.
    trusted_proxy_hops: int = field(default_factory=lambda: _int("TRUSTED_PROXY_HOPS", 0))
    # The win-chance model trains once this many games with timelines are cached, and retrains as that grows.
    win_model_min_games: int = field(default_factory=lambda: _int("WIN_MODEL_MIN_GAMES", 150))
    # Most recent games used to train it, which bounds memory and training time.
    win_model_max_games: int = field(default_factory=lambda: _int("WIN_MODEL_MAX_GAMES", 4000))
    # Ranked games the background crawler may download per hour for the population models (0 turns it off).
    # Each game costs two Riot calls; a development key allows about 3,000 calls an hour in total.
    crawl_matches_per_hour: int = field(default_factory=lambda: _int("CRAWL_MATCHES_PER_HOUR", 300))
    # Servers to crawl, e.g. "na1,euw1". Empty: the servers of players who've been looked up.
    crawl_platforms: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            p.strip().lower() for p in os.getenv("CRAWL_PLATFORMS", "").split(",") if p.strip()
        )
    )
    # Train shared models and extract population rows on the server. Off for small hosts, where the models are
    # trained on a PC (python -m lol_stat_tracker.pc) and shipped in web/published_models instead.
    server_training: bool = field(
        default_factory=lambda: os.getenv("SERVER_TRAINING", "1").strip().lower() not in {"0", "false", "no"}
    )
    # Population models train once this many player-games (ten per game) are stored.
    population_min_rows: int = field(default_factory=lambda: _int("POPULATION_MIN_ROWS", 3000))
    population_max_rows: int = field(default_factory=lambda: _int("POPULATION_MAX_ROWS", 200000))
    # Optional AI write-up of a player's coaching, off unless AI_WRITEUP=1 and ANTHROPIC_API_KEY are both set.
    ai_writeup: bool = field(default_factory=lambda: os.getenv("AI_WRITEUP", "0").strip() in {"1", "true", "yes"})
    ai_writeup_model: str = field(default_factory=lambda: os.getenv("AI_WRITEUP_MODEL", "claude-opus-5-5").strip())
    # Site-wide cap on new write-ups per day (each one is a paid API call); cached ones don't count.
    ai_writeups_per_day: int = field(default_factory=lambda: _int("AI_WRITEUPS_PER_DAY", 200))
    allowed_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip())
    )


def get_settings() -> Settings:
    return Settings()
