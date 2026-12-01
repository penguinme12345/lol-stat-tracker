"""Sync and report logic for the web app. Everything here takes a session and a Riot client, no globals."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from lol_stat_tracker.coaching_engine_v2 import generate_deep_analysis_report, generate_intelligence_report
from lol_stat_tracker.features import _extract_row, is_supported_match
from lol_stat_tracker.insights import last_game_summary, prepare_frame, weekly_summary
from lol_stat_tracker.riot_client import RiotAPIError, RiotClient
from lol_stat_tracker.train import MIN_MATCHES_TO_TRAIN, fit_models
from lol_stat_tracker.web.models import (
    FEATURE_VERSION,
    Match,
    Player,
    PlayerMatch,
    PlayerReport,
    SyncJob,
    pack,
    unpack,
    utcnow,
)

logger = logging.getLogger(__name__)

ACTIVE_STATUSES = ("queued", "running")

ClientFactory = Callable[[str], RiotClient]


class CooldownError(Exception):
    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__(f"This player was just synced. Try again in {retry_after_seconds} seconds.")
        self.retry_after_seconds = retry_after_seconds


def parse_riot_id(riot_id: str) -> tuple[str, str]:
    name, sep, tag = riot_id.strip().rpartition("#")
    if not sep or not name.strip() or not tag.strip():
        raise ValueError("Enter your Riot ID as Name#TAG, for example Faker#KR1.")
    return name.strip(), tag.strip()


def riot_id_key(game_name: str, tag_line: str) -> str:
    return f"{game_name}#{tag_line}".casefold()


# ---------------------------------------------------------------------------
# Players and jobs
# ---------------------------------------------------------------------------


def upsert_player(session: Session, client: RiotClient, platform: str, game_name: str, tag_line: str) -> Player:
    """Resolve a Riot ID to a PUUID (one Riot call) and store or update the player."""
    account = client.get_account(game_name, tag_line)
    puuid = account["puuid"]
    # Riot returns the canonical capitalization.
    game_name = account.get("gameName") or game_name
    tag_line = account.get("tagLine") or tag_line
    player = session.get(Player, puuid)
    if player is None:
        player = Player(puuid=puuid)
        session.add(player)
    player.game_name = game_name
    player.tag_line = tag_line
    player.riot_id_key = riot_id_key(game_name, tag_line)
    player.platform = platform
    player.region = client.region
    session.flush()
    return player


def find_player(session: Session, platform: str, game_name: str, tag_line: str) -> Player | None:
    return session.scalars(
        select(Player).where(Player.riot_id_key == riot_id_key(game_name, tag_line), Player.platform == platform)
    ).first()


def active_job(session: Session, puuid: str) -> SyncJob | None:
    return session.scalars(
        select(SyncJob).where(SyncJob.puuid == puuid, SyncJob.status.in_(ACTIVE_STATUSES)).order_by(SyncJob.id)
    ).first()


def latest_job(session: Session, puuid: str) -> SyncJob | None:
    return session.scalars(select(SyncJob).where(SyncJob.puuid == puuid).order_by(SyncJob.id.desc())).first()


def enqueue_sync(session: Session, player: Player, cooldown_seconds: int) -> SyncJob:
    """Queue a sync, reusing one that's already queued or running, and enforcing a refresh cooldown."""
    existing = active_job(session, player.puuid)
    if existing:
        return existing
    if player.last_synced_at is not None and cooldown_seconds > 0:
        last = player.last_synced_at
        if last.tzinfo is None:
            last = last.replace(tzinfo=UTC)
        wait = (last + timedelta(seconds=cooldown_seconds)) - utcnow()
        if wait.total_seconds() > 0:
            raise CooldownError(math.ceil(wait.total_seconds()))
    job = SyncJob(puuid=player.puuid, status="queued", message="Waiting in line")
    session.add(job)
    session.flush()
    return job


def queue_position(session: Session, job: SyncJob) -> int:
    if job.status != "queued":
        return 0
    ahead = session.scalar(
        select(func.count()).select_from(SyncJob).where(SyncJob.status == "queued", SyncJob.id < job.id)
    )
    return int(ahead or 0) + 1


def job_dict(session: Session, job: SyncJob) -> dict[str, Any]:
    return {
        "id": job.id,
        "puuid": job.puuid,
        "status": job.status,
        "total": job.total,
        "done": job.done,
        "new_matches": job.new_matches,
        "message": job.message,
        "error": job.error,
        "queue_position": queue_position(session, job),
        "created_at": job.created_at,
        "finished_at": job.finished_at,
    }


def player_dict(player: Player) -> dict[str, Any]:
    return {
        "puuid": player.puuid,
        "game_name": player.game_name,
        "tag_line": player.tag_line,
        "riot_id": f"{player.game_name}#{player.tag_line}",
        "platform": player.platform,
        "region": player.region,
        "last_synced_at": player.last_synced_at,
    }


def claim_next_job(session: Session) -> SyncJob | None:
    job = session.scalars(
        select(SyncJob)
        .where(SyncJob.status == "queued")
        .order_by(SyncJob.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    ).first()
    if job is None:
        return None
    job.status = "running"
    job.started_at = utcnow()
    job.message = "Starting"
    session.flush()
    return job


def requeue_interrupted_jobs(session: Session) -> int:
    """Jobs left 'running' by a crash or restart go back in the queue."""
    jobs = session.scalars(select(SyncJob).where(SyncJob.status == "running")).all()
    for job in jobs:
        job.status = "queued"
        job.message = "Waiting in line"
    return len(jobs)


# ---------------------------------------------------------------------------
# Sync
# ---------------------------------------------------------------------------


def _ensure_match(session: Session, client: RiotClient, match_id: str) -> tuple[Match, bool]:
    """Return the cached match or fetch it. Timelines are only fetched for games we analyze."""
    match = session.get(Match, match_id)
    fetched = False
    if match is None:
        payload = client.get_match(match_id)
        info = payload.get("info", {})
        match = Match(
            match_id=match_id,
            region=client.region,
            queue_id=int(info.get("queueId", 0) or 0),
            game_end_ms=int(info.get("gameEndTimestamp") or info.get("gameCreation") or 0),
            payload=pack(payload),
        )
        session.add(match)
        fetched = True
    if match.timeline is None and is_supported_match(unpack(match.payload) or {}):
        try:
            match.timeline = pack(client.get_match_timeline(match_id))
        except RiotAPIError as exc:
            logger.warning("Timeline unavailable for %s: %s", match_id, exc)
    return match, fetched


def _link_player_match(session: Session, puuid: str, match: Match) -> None:
    link = session.get(PlayerMatch, (puuid, match.match_id))
    if link is not None and link.feature_version == FEATURE_VERSION and link.features is not None:
        return
    payload = unpack(match.payload) or {}
    supported = is_supported_match(payload)
    features = None
    if supported:
        row = _extract_row(payload, puuid, timeline_payload=unpack(match.timeline))
        features = _jsonable(row) if row else None
    if link is None:
        link = PlayerMatch(puuid=puuid, match_id=match.match_id)
        session.add(link)
    link.game_end_ms = match.game_end_ms
    link.supported = supported and features is not None
    link.features = features
    link.feature_version = FEATURE_VERSION


def run_sync(session_scope, job_id: int, client_factory: ClientFactory, match_count: int) -> None:
    """Run one sync job. `session_scope` is Database.session; progress is committed as it goes."""
    with session_scope() as session:
        job = session.get(SyncJob, job_id)
        player = session.get(Player, job.puuid) if job else None
        if job is None or player is None:
            return
        puuid, region = player.puuid, player.region

    try:
        client = client_factory(region)
        match_ids = client.get_match_ids(puuid, count=match_count)
        with session_scope() as session:
            job = session.get(SyncJob, job_id)
            job.total = len(match_ids)
            job.message = f"Found {len(match_ids)} recent games"

        new_matches = 0
        for index, match_id in enumerate(match_ids, start=1):
            with session_scope() as session:
                match, fetched = _ensure_match(session, client, match_id)
                session.flush()
                _link_player_match(session, puuid, match)
                new_matches += int(fetched)
                job = session.get(SyncJob, job_id)
                job.done = index
                job.new_matches = new_matches
                job.message = f"Downloaded {index} of {len(match_ids)} games"

        with session_scope() as session:
            job = session.get(SyncJob, job_id)
            job.message = "Analyzing your games"
        with session_scope() as session:
            build_report(session, puuid)
            player = session.get(Player, puuid)
            player.last_synced_at = utcnow()
            job = session.get(SyncJob, job_id)
            job.status = "done"
            job.message = "Done"
            job.finished_at = utcnow()
    except Exception as exc:
        logger.exception("Sync job %s failed", job_id)
        with session_scope() as session:
            job = session.get(SyncJob, job_id)
            job.status = "failed"
            job.error = str(exc) if isinstance(exc, (RiotAPIError, ValueError)) else "Unexpected error during sync."
            job.message = "Failed"
            job.finished_at = utcnow()


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def player_frame(session: Session, puuid: str) -> pd.DataFrame:
    rows = session.scalars(
        select(PlayerMatch.features).where(
            PlayerMatch.puuid == puuid, PlayerMatch.supported.is_(True), PlayerMatch.features.is_not(None)
        )
    ).all()
    if not rows:
        return pd.DataFrame()
    return prepare_frame(pd.DataFrame(list(rows)))


def build_report(session: Session, puuid: str) -> PlayerReport:
    df = player_frame(session, puuid)
    report = session.get(PlayerReport, puuid)
    if report is None:
        report = PlayerReport(puuid=puuid)
        session.add(report)
    report.generated_at = utcnow()
    report.games_analyzed = len(df)

    if len(df) < MIN_MATCHES_TO_TRAIN:
        report.status = "insufficient_games"
        report.report = _jsonable(
            {
                "games_needed": MIN_MATCHES_TO_TRAIN,
                "basics": _basic_stats(df),
                "weekly": weekly_summary(df, {}) if not df.empty else None,
            }
        )
        return report

    trained = fit_models(df)
    report.status = "ready"
    report.report = _jsonable(
        {
            "basics": _basic_stats(df),
            "intelligence": generate_intelligence_report(
                df=df, metrics=trained.metrics, model=trained.model, early_model=trained.early_model
            ),
            "deep": generate_deep_analysis_report(df=df, metrics=trained.metrics, model=trained.model),
            "last_game": last_game_summary(df, trained.metrics, trained.model),
            "weekly": weekly_summary(df, trained.metrics),
            "model_metrics": trained.metrics,
        }
    )
    return report


def _basic_stats(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"games": 0}
    return {
        "games": int(len(df)),
        "win_rate": float(df["win"].mean()),
        "avg_kda": float(df["kda"].mean()),
        "avg_cs_per_min": float(df["cs_per_min"].mean()),
        "avg_vision_per_min": float(df["vision_per_min"].mean()),
        "most_played": df["champion"].value_counts().head(3).to_dict(),
    }


def recent_matches(session: Session, puuid: str, limit: int = 20) -> list[dict[str, Any]]:
    links = session.scalars(
        select(PlayerMatch)
        .where(PlayerMatch.puuid == puuid, PlayerMatch.supported.is_(True))
        .order_by(PlayerMatch.game_end_ms.desc())
        .limit(limit)
    ).all()
    keys = (
        "match_id",
        "timestamp",
        "queue_id",
        "duration_min",
        "champion",
        "role",
        "win",
        "kills",
        "deaths",
        "assists",
        "kda",
        "cs_per_min",
        "gold_per_min",
        "damage_per_min",
        "vision_score",
        "gold_diff_10",
    )
    return [{k: (link.features or {}).get(k) for k in keys} for link in links]


def _jsonable(value: Any) -> Any:
    """Convert numpy/pandas values (and NaN/inf) into plain JSON-safe Python."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value
