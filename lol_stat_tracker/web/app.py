"""FastAPI app for the hosted website: player lookup, background sync, and coaching reports.

Run locally:  uv run uvicorn lol_stat_tracker.web.app:app --reload
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from lol_stat_tracker.jsonsafe import jsonable
from lol_stat_tracker.ml import bundle
from lol_stat_tracker.riot_client import (
    PLATFORM_ROUTING,
    RateLimiter,
    RiotAPIError,
    RiotClient,
    _parse_rate_limits,
)
from lol_stat_tracker.web import achievements, lp, queues, service, writeup
from lol_stat_tracker.web.crawler import Crawler
from lol_stat_tracker.web.db import Database
from lol_stat_tracker.web.models import Player, PlayerReport, SyncJob, utcnow
from lol_stat_tracker.web.settings import Settings, get_settings
from lol_stat_tracker.web.worker import SyncWorker

logger = logging.getLogger(__name__)

# Built React app (frontend/ -> `npm run build`). Missing in a backend-only checkout.
UI_DIR = Path(__file__).parent / "ui"


class LookupRequest(BaseModel):
    riot_id: str = Field(min_length=3, max_length=40, description="Riot ID as Name#TAG")
    server: str = Field(description="Server, e.g. na1, euw1, kr, oc1")

    @field_validator("server")
    @classmethod
    def _known_server(cls, value: str) -> str:
        key = value.strip().lower()
        if key not in PLATFORM_ROUTING:
            raise ValueError(f"Unknown server. Use one of: {', '.join(sorted(PLATFORM_ROUTING))}")
        return key


class IpRateLimiter:
    """Small in-memory sliding window per client IP, for abuse protection on endpoints that cost Riot calls."""

    def __init__(
        self, limit: int, window_seconds: float = 60.0, message: str = "Too many lookups. Wait a minute and try again."
    ) -> None:
        self.message = message
        self.limit = limit
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        if self.limit <= 0:
            return
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                retry = int(self.window - (now - hits[0])) + 1
                raise HTTPException(
                    status_code=429,
                    detail=self.message,
                    headers={"Retry-After": str(retry)},
                )
            hits.append(now)


def resolve_client_ip(request: Request, trusted_proxy_hops: int) -> str:
    """The caller's IP for rate limiting.

    Clients can put anything in X-Forwarded-For; each proxy in front of us appends the address it saw. So with N
    trusted proxies, the Nth entry from the right is the first one a client couldn't have forged.
    """
    peer = request.client.host if request.client else "unknown"
    if trusted_proxy_hops <= 0:
        return peer
    hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
    if len(hops) >= trusted_proxy_hops:
        return hops[-trusted_proxy_hops]
    return peer


def default_client_factory(settings: Settings):
    """One rate limiter per routing region, shared by the worker and request handlers (Riot limits per region)."""
    limiters: dict[str, RateLimiter] = {}
    lock = threading.Lock()

    def factory(region: str) -> RiotClient:
        if not settings.riot_api_key:
            raise RiotAPIError("The server is missing its Riot API key.", status_code=503)
        with lock:
            limiter = limiters.setdefault(region, RateLimiter(_parse_rate_limits(None)))
        return RiotClient(api_key=settings.riot_api_key, region=region, rate_limiter=limiter)

    return factory


def create_app(
    settings: Settings | None = None,
    db: Database | None = None,
    client_factory: service.ClientFactory | None = None,
    start_worker: bool | None = None,
    ui_dir: Path | None = None,
    writer: writeup.Writer | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    db = db or Database(settings.database_url)
    client_factory = client_factory or default_client_factory(settings)
    worker = SyncWorker(
        db,
        client_factory,
        settings.sync_match_count,
        win_model_min_games=settings.win_model_min_games,
        win_model_max_games=settings.win_model_max_games,
        crawler=Crawler(client_factory, settings.crawl_matches_per_hour, settings.crawl_platforms),
        population_min_rows=settings.population_min_rows,
        population_max_rows=settings.population_max_rows,
        server_training=settings.server_training,
    )
    run_worker = settings.run_worker if start_worker is None else start_worker
    lookup_limiter = IpRateLimiter(settings.lookups_per_ip_per_minute)
    writer = writer or writeup.default_writer(settings.ai_writeup, settings.ai_writeup_model)
    writeup_limiter = IpRateLimiter(3, message="Too many write-ups. Wait a minute and try again.")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if db.engine.url.get_backend_name() == "sqlite":
            # Local development convenience; production uses Alembic migrations.
            database = db.engine.url.database
            if database and database != ":memory:":
                Path(database).parent.mkdir(parents=True, exist_ok=True)
            db.create_all()
        try:
            with db.session() as session:
                # A server that trains its own models keeps them; the bundle only fills gaps.
                bundle.import_bundle(session, keep_server_trained=settings.server_training)
        except Exception:
            logger.exception("Couldn't load the bundled models; the site runs without them")
        if run_worker:
            worker.start()
        yield
        if run_worker:
            worker.stop()

    app = FastAPI(title="LoL Coach Tracker", version="2.0.0", lifespan=lifespan)
    app.state.db = db
    app.state.worker = worker

    if settings.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.allowed_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    def client_ip(request: Request) -> str:
        return resolve_client_ip(request, settings.trusted_proxy_hops)

    @app.exception_handler(RiotAPIError)
    async def _riot_error(_: Request, exc: RiotAPIError) -> JSONResponse:
        status = exc.status_code if exc.status_code in {400, 404, 503} else 502
        if exc.status_code in {401, 403}:
            logger.error("Riot API key rejected: %s", exc)
            return JSONResponse(status_code=503, content={"detail": "Riot data is temporarily unavailable."})
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    @app.exception_handler(service.CooldownError)
    async def _cooldown(_: Request, exc: service.CooldownError) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content={"detail": str(exc)},
            headers={"Retry-After": str(exc.retry_after_seconds)},
        )

    def _queue_or_422(queue: str) -> str:
        try:
            return queues.normalize(queue)
        except queues.UnknownQueueGroup as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def _player_or_404(session, puuid: str) -> Player:
        player = session.get(Player, puuid)
        if player is None:
            raise HTTPException(status_code=404, detail="Player not found. Look them up first.")
        return player

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/players")
    def lookup_player(body: LookupRequest, request: Request) -> dict[str, Any]:
        """Find a player by Riot ID and queue a sync of their recent games."""
        lookup_limiter.check(client_ip(request))
        try:
            game_name, tag_line = service.parse_riot_id(body.riot_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        region = PLATFORM_ROUTING[body.server]
        with db.session() as session:
            player = service.find_player(session, body.server, game_name, tag_line)
            if player is None:
                player = service.upsert_player(session, client_factory(region), body.server, game_name, tag_line)
            try:
                job = service.enqueue_sync(session, player, settings.refresh_cooldown_seconds)
            except service.CooldownError:
                job = service.latest_job(session, player.puuid)
            result = {"player": service.player_dict(player), "job": service.job_dict(session, job) if job else None}
        worker.notify()
        return result

    @app.post("/api/players/{puuid}/refresh")
    def refresh_player(puuid: str, request: Request) -> dict[str, Any]:
        lookup_limiter.check(client_ip(request))
        with db.session() as session:
            player = _player_or_404(session, puuid)
            job = service.enqueue_sync(session, player, settings.refresh_cooldown_seconds)
            result = {"job": service.job_dict(session, job)}
        worker.notify()
        return result

    @app.get("/api/players/{puuid}")
    def get_player(puuid: str) -> dict[str, Any]:
        with db.session() as session:
            player = _player_or_404(session, puuid)
            job = service.latest_job(session, puuid)
            return {"player": service.player_dict(player), "job": service.job_dict(session, job) if job else None}

    @app.get("/api/lookup/{server}/{riot_id}")
    def find_cached_player(server: str, riot_id: str) -> dict[str, Any]:
        """Find an already-synced player by server and Name-TAG (for shareable URLs). Never calls Riot."""
        name, _, tag = riot_id.rpartition("-")
        if not name or not tag:
            raise HTTPException(status_code=422, detail="Use Name-TAG in the URL.")
        with db.session() as session:
            player = service.find_player(session, server.lower(), name, tag)
            if player is None:
                raise HTTPException(status_code=404, detail="Player not found. Look them up first.")
            return {"player": service.player_dict(player)}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: int) -> dict[str, Any]:
        with db.session() as session:
            job = session.get(SyncJob, job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found.")
            return service.job_dict(session, job)

    @app.get("/api/players/{puuid}/matches")
    def get_matches(puuid: str, limit: int = 20, queue: str = queues.ALL) -> dict[str, Any]:
        limit = max(1, min(limit, 100))
        queue = _queue_or_422(queue)
        with db.session() as session:
            _player_or_404(session, puuid)
            matches = service.recent_matches(session, puuid, limit, queue)
            lp_by_match = lp.per_match(lp.history(session, puuid, opponents=False))
            for m in matches:
                m["lp"] = lp_by_match.get(m["match_id"])
            return {"matches": matches}

    @app.get("/api/players/{puuid}/champions")
    def get_champions(puuid: str, queue: str = queues.ALL) -> dict[str, Any]:
        queue = _queue_or_422(queue)
        with db.session() as session:
            _player_or_404(session, puuid)
            return {"champions": service.champion_stats(session, puuid, queue)}

    @app.get("/api/players/{puuid}/queues")
    def get_queues(puuid: str) -> dict[str, Any]:
        """Game modes the player has analyzed games in, for the site's mode filter."""
        with db.session() as session:
            _player_or_404(session, puuid)
            return {"queues": service.queue_options(session, puuid)}

    @app.get("/api/players/{puuid}/throws")
    def get_throws(puuid: str, games: int = 20, queue: str = queues.ALL) -> dict[str, Any]:
        """The plays that cost the most win chance across recent games, and which ones were the player's own."""
        games = max(1, min(games, 50))
        queue = _queue_or_422(queue)
        with db.session() as session:
            _player_or_404(session, puuid)
            return service.throws(session, puuid, games, queue)

    @app.get("/api/players/{puuid}/matchups")
    def get_matchups(puuid: str, queue: str = queues.ALL, role: str | None = None) -> dict[str, Any]:
        """Record and averages against each lane opponent champion, for one game mode and (optionally) one role."""
        queue = _queue_or_422(queue)
        role = (role or "").upper() or None
        with db.session() as session:
            _player_or_404(session, puuid)
            lp_by_match = lp.per_match(lp.history(session, puuid, opponents=False))
            return service.matchup_pool(session, puuid, queue, role, lp_by_match)

    @app.get("/api/players/{puuid}/achievements")
    def get_achievements(puuid: str) -> dict[str, Any]:
        """Every achievement with this player's unlocks and how rare it is across the games stored on the site."""
        with db.session() as session:
            _player_or_404(session, puuid)
            achievements.ensure_player(session, puuid)
            return jsonable(achievements.collection(session, puuid))

    @app.get("/api/players/{puuid}/lp")
    def get_lp(puuid: str) -> dict[str, Any]:
        """Ranked Solo/Duo LP per game, from rank snapshots taken at each update (see web.lp for what's exact)."""
        with db.session() as session:
            _player_or_404(session, puuid)
            return jsonable(lp.history(session, puuid))

    @app.get("/api/players/{puuid}/matches/{match_id}")
    def get_match_detail(puuid: str, match_id: str) -> dict[str, Any]:
        with db.session() as session:
            _player_or_404(session, puuid)
            detail = service.match_detail(session, puuid, match_id, settings.win_model_min_games)
            if detail is None:
                raise HTTPException(status_code=404, detail="Match not found for this player.")
            return detail

    @app.get("/api/players/{puuid}/report")
    def get_report(puuid: str, queue: str = queues.ALL) -> dict[str, Any]:
        """The coaching report. With a game mode, the same report built from only that mode's games."""
        queue = _queue_or_422(queue)
        with db.session() as session:
            _player_or_404(session, puuid)
            report = session.get(PlayerReport, puuid)
            if report is None:
                raise HTTPException(status_code=404, detail="No report yet. A sync has to finish first.")
            generated_at = report.generated_at
            if queue != queues.ALL:
                filtered = service.queue_report(session, puuid, queue)
                if filtered and isinstance(filtered.get("report"), dict):
                    body = dict(filtered["report"])
                    body["playstyle"] = service.ensure_playstyle(session, puuid, queue, body)
                    filtered = {**filtered, "report": body}
                return {
                    **filtered,
                    "queue": queue,
                    "generated_at": generated_at,
                    # The AI note is about all of a player's games.
                    "writeup_enabled": False,
                }
            body = {k: v for k, v in (report.report or {}).items() if k != "by_queue"}
            # Reports saved before the playstyle wheel existed get it now instead of at the next update.
            body["playstyle"] = service.ensure_playstyle(session, puuid, queues.ALL, body)
            return {
                "status": report.status,
                "games_analyzed": report.games_analyzed,
                "generated_at": generated_at,
                "queue": queues.ALL,
                "report": body,
                "writeup_enabled": writer is not None and bool(body.get("coaching")),
            }

    @app.post("/api/players/{puuid}/writeup")
    def make_writeup(puuid: str, request: Request) -> dict[str, Any]:
        """The AI write-up for the player's current report: the stored one, or a new one if there's none yet."""
        if writer is None:
            raise HTTPException(status_code=404, detail="Write-ups aren't turned on for this site.")
        with db.session() as session:
            _player_or_404(session, puuid)
            report = session.get(PlayerReport, puuid)
            stored = ((report.report or {}).get("writeup") if report else None) or None
            if stored:
                return {**stored, "cached": True}
            given = writeup.facts(report.report or {}, report.games_analyzed) if report else None
            if given is None:
                raise HTTPException(status_code=404, detail="There's no coaching to write up yet.")
            generated_at = report.generated_at
        writeup_limiter.check(client_ip(request))
        if not writeup.claim(db, puuid):
            raise HTTPException(status_code=409, detail="Your note is already being written. Try again in a moment.")
        try:
            if not writeup.reserve_daily_slot(db, settings.ai_writeups_per_day):
                raise HTTPException(status_code=503, detail="Today's write-ups are used up. Try again tomorrow.")
            try:
                text = writer.write(given)
            except writeup.WriteupUnavailable as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            result = {"text": text, "model": writer.model, "written_at": utcnow().isoformat()}
            with db.session() as session:
                report = session.get(PlayerReport, puuid)
                # A sync replaced the report while the note was being written: it describes old numbers.
                if report is None or report.generated_at != generated_at:
                    raise HTTPException(
                        status_code=409, detail="Your games were just updated. Ask again for a note on the new numbers."
                    )
                report.report = {**(report.report or {}), "writeup": result}
        finally:
            writeup.release(db, puuid)
        return {**result, "cached": False}

    _mount_ui(app, ui_dir or UI_DIR)
    return app


def _mount_ui(app: FastAPI, ui_dir: Path) -> None:
    """Serve the single-page app: real files from the build, index.html for every other non-API path."""
    index = ui_dir / "index.html"
    if (ui_dir / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=ui_dir / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found.")
        if not index.exists():
            return JSONResponse(
                status_code=503,
                content={"detail": "The web UI isn't built. Run `npm run build` in frontend/."},
            )
        candidate = (ui_dir / path).resolve()
        if path and candidate.is_file() and candidate.is_relative_to(ui_dir.resolve()):
            return FileResponse(candidate)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


# Entry point for uvicorn/gunicorn: `uvicorn lol_stat_tracker.web.app:app`
app = create_app()
