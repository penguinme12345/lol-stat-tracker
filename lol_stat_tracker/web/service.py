"""Sync and report logic for the web app. Everything here takes a session and a Riot client, no globals."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from datetime import UTC, timedelta
from typing import Any

import pandas as pd
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from lol_stat_tracker.features import _extract_row, _participant_lookup, is_supported_match
from lol_stat_tracker.insights import last_game_summary, prepare_frame, weekly_summary
from lol_stat_tracker.jsonsafe import jsonable as _jsonable
from lol_stat_tracker.ml import winprob
from lol_stat_tracker.riot_client import RANKED_SOLO_QUEUE_ID, RiotAPIError, RiotClient, solo_rank
from lol_stat_tracker.train import MIN_MATCHES_TO_TRAIN, fit_models
from lol_stat_tracker.web import achievements, coaching_report, lp, ml_jobs, queues
from lol_stat_tracker.web.models import (
    FEATURE_VERSION,
    Match,
    ParticipantGame,
    Player,
    PlayerAchievement,
    PlayerMatch,
    PlayerReport,
    RankSnapshot,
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
        "rank": {"tier": player.tier, "division": player.division, "lp": player.lp} if player.tier else None,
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


def _ensure_match(session: Session, client: RiotClient, match_id: str, puuid: str | None = None) -> tuple[Match, bool]:
    """Return the cached match or fetch it. Timelines are only fetched for games we analyze.

    With `puuid`, a cached copy that doesn't list that player is fetched again: Riot encrypts PUUIDs per API key, so
    games saved under an older key carry IDs the current key's player can't be matched to.
    """
    match = session.get(Match, match_id)
    fetched = False
    if match is not None and puuid and puuid not in _match_puuids(match):
        payload = client.get_match(match_id)
        match.payload = pack(payload)
        match.timeline = None
        match.participants_extracted = False
        # Population rows carry the old IDs; drop them so re-extraction doesn't count the game twice.
        session.execute(delete(ParticipantGame).where(ParticipantGame.match_id == match_id))
        fetched = True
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


def _match_puuids(match: Match) -> set[str]:
    payload = unpack(match.payload) or {}
    ids = set(payload.get("metadata", {}).get("participants") or [])
    ids |= {p.get("puuid") for p in payload.get("info", {}).get("participants", []) if p.get("puuid")}
    return ids


def is_stale_puuid_error(exc: RiotAPIError) -> bool:
    """Riot answers 400 ("Exception decrypting ...") for a PUUID that was issued to a different API key."""
    return exc.status_code == 400


def rekey_player(session: Session, client: RiotClient, puuid: str) -> str | None:
    """Look the player's Riot ID up again with the current key and move them to the PUUID it returns.

    Their old games and report are dropped (they're rebuilt by the sync that follows); sync jobs move with them.
    Returns the new PUUID, or None when the lookup gives back the same one (the 400 had another cause).
    """
    old = session.get(Player, puuid)
    if old is None:
        return None
    account = client.get_account(old.game_name, old.tag_line)
    new_puuid = account["puuid"]
    if new_puuid == puuid:
        return None
    player = session.get(Player, new_puuid)
    if player is None:
        player = Player(puuid=new_puuid, created_at=old.created_at)
        session.add(player)
    player.game_name = account.get("gameName") or old.game_name
    player.tag_line = account.get("tagLine") or old.tag_line
    player.riot_id_key = riot_id_key(player.game_name, player.tag_line)
    player.platform, player.region = old.platform, old.region
    player.tier, player.division, player.lp = old.tier, old.division, old.lp
    session.flush()
    for job in session.scalars(select(SyncJob).where(SyncJob.puuid == puuid)).all():
        job.puuid = new_puuid
    # Badges are kept for good, so they move to the new ID rather than being rebuilt from games Riot may no longer list.
    for badge in session.scalars(select(PlayerAchievement).where(PlayerAchievement.puuid == puuid)).all():
        if session.get(PlayerAchievement, (new_puuid, badge.key)) is None:
            session.add(
                PlayerAchievement(
                    puuid=new_puuid,
                    key=badge.key,
                    count=badge.count,
                    first_match_id=badge.first_match_id,
                    first_end_ms=badge.first_end_ms,
                    last_match_id=badge.last_match_id,
                    last_end_ms=badge.last_end_ms,
                )
            )
        session.delete(badge)
    # Explicit deletes: SQLite doesn't enforce ON DELETE CASCADE unless foreign keys are switched on.
    for model in (PlayerMatch, PlayerReport, RankSnapshot):
        for row in session.scalars(select(model).where(model.puuid == puuid)).all():
            session.delete(row)
    session.flush()
    session.delete(old)
    session.flush()
    logger.info("Re-keyed player %s… to %s… after an API key change", puuid[:8], new_puuid[:8])
    return new_puuid


_RANK_UNKNOWN = object()


def _fetch_rank(client: RiotClient, platform: str, puuid: str) -> Any:
    """Ranked Solo/Duo entry, None if unranked, or _RANK_UNKNOWN if the request failed (never fails the sync)."""
    try:
        return solo_rank(client.get_ranked_entries(platform, puuid))
    except (RiotAPIError, ValueError, AttributeError) as exc:
        logger.info("Rank unavailable for %s: %s", puuid[:8], exc)
        return _RANK_UNKNOWN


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
    link.achievements = None  # re-checked by achievements.rebuild_player at the end of the sync


def run_sync(session_scope, job_id: int, client_factory: ClientFactory, match_count: int) -> None:
    """Run one sync job. `session_scope` is Database.session; progress is committed as it goes."""
    with session_scope() as session:
        job = session.get(SyncJob, job_id)
        player = session.get(Player, job.puuid) if job else None
        if job is None or player is None:
            return
        puuid, region, platform = player.puuid, player.region, player.platform

    try:
        client = client_factory(region)
        try:
            match_ids = client.get_match_ids(puuid, count=match_count)
        except RiotAPIError as exc:
            if not is_stale_puuid_error(exc):
                raise
            with session_scope() as session:
                new_puuid = rekey_player(session, client, puuid)
            if new_puuid is None:
                raise
            puuid = new_puuid
            match_ids = client.get_match_ids(puuid, count=match_count)
        rank = _fetch_rank(client, platform, puuid)
        with session_scope() as session:
            player = session.get(Player, puuid)
            if rank is not _RANK_UNKNOWN:
                # Keep the last known rank when the lookup failed; clear it only when Riot says unranked.
                player.tier = rank["tier"] if rank else None
                player.division = rank["division"] if rank else None
                player.lp = rank["lp"] if rank else None
            tier = player.tier
        with session_scope() as session:
            job = session.get(SyncJob, job_id)
            job.total = len(match_ids)
            job.message = f"Found {len(match_ids)} recent games"

        new_matches = 0
        for index, match_id in enumerate(match_ids, start=1):
            with session_scope() as session:
                match, fetched = _ensure_match(session, client, match_id, puuid)
                # Only Ranked Solo/Duo games say anything about the Solo/Duo tier; normals and Flex stay untagged.
                if match.rank_tier is None and tier is not None and match.queue_id == RANKED_SOLO_QUEUE_ID:
                    match.rank_tier = tier
                session.flush()
                _link_player_match(session, puuid, match)
                achievements.count_match(session, match)
                new_matches += int(fetched)
                job = session.get(SyncJob, job_id)
                job.done = index
                job.new_matches = new_matches
                job.message = f"Downloaded {index} of {len(match_ids)} games"

        with session_scope() as session:
            job = session.get(SyncJob, job_id)
            job.message = "Analyzing your games"
        with session_scope() as session:
            if rank is not _RANK_UNKNOWN:
                # After the games are stored, so the snapshot knows which games came before it.
                lp.record_snapshot(session, puuid, rank)
            achievements.rebuild_player(session, puuid)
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


def player_frame(session: Session, puuid: str, queue: str | None = None) -> pd.DataFrame:
    """The player's analyzed games as a frame, optionally only one game mode (see web.queues)."""
    rows = session.scalars(
        select(PlayerMatch.features).where(
            PlayerMatch.puuid == puuid, PlayerMatch.supported.is_(True), PlayerMatch.features.is_not(None)
        )
    ).all()
    wanted = queues.queue_ids(queue)
    if wanted is not None:
        rows = [r for r in rows if int((r or {}).get("queue_id") or 0) in wanted]
    if not rows:
        return pd.DataFrame()
    return prepare_frame(pd.DataFrame(list(rows)))


def report_payload(session: Session, puuid: str, df: pd.DataFrame) -> tuple[str, dict[str, Any]]:
    """(status, report) for a set of games: everything the Overview, Trends and Coaching pages show."""
    comparison = _population_comparison(session, puuid, df)
    style = _playstyle(session, puuid, df)
    if len(df) < MIN_MATCHES_TO_TRAIN:
        evidence = {
            "reliability": "low",
            "reasons": [f"Your own model needs {MIN_MATCHES_TO_TRAIN} games; you have {len(df)}."],
            "games": int(len(df)),
            "games_tested": 0,
        }
        coaching, explanations = (
            coaching_report.build(session, df, None, comparison, evidence) if len(df) >= 5 else (None, {})
        )
        return "insufficient_games", {
            "games_needed": MIN_MATCHES_TO_TRAIN,
            "population": comparison,
            "coaching": coaching,
            "explanations": explanations,
            "basics": _basic_stats(df),
            "playstyle": style,
            "weekly": weekly_summary(df, {}) if not df.empty else None,
        }

    trained = fit_models(df)
    coaching, explanations = coaching_report.build(session, df, trained, comparison, model_evidence(trained.metrics))
    return "ready", {
        "basics": _basic_stats(df),
        "playstyle": style,
        "population": comparison,
        "coaching": coaching,
        "explanations": explanations,
        "last_game": last_game_summary(df, trained.metrics, trained.model),
        "weekly": weekly_summary(df, trained.metrics),
        "model_metrics": {k: v for k, v in trained.metrics.items() if k != "evaluation"},
    }


def build_report(session: Session, puuid: str) -> PlayerReport:
    df = player_frame(session, puuid)
    status, payload = report_payload(session, puuid, df)
    return _save_report(session, puuid, status, len(df), payload)


def queue_report(session: Session, puuid: str, queue: str) -> dict[str, Any] | None:
    """The report for one game mode, built on first request and kept with the main report until the next sync.

    Returns {"status", "games_analyzed", "report"}, or None when there's no main report yet.
    """
    key = queues.normalize(queue)
    report = session.get(PlayerReport, puuid)
    if report is None:
        return None
    stored = report.report or {}
    if key == queues.ALL:
        return {"status": report.status, "games_analyzed": report.games_analyzed, "report": stored}
    cached = (stored.get("by_queue") or {}).get(key)
    if cached is None:
        df = player_frame(session, puuid, key)
        status, payload = report_payload(session, puuid, df)
        # Explanations are per match and already in the main report; don't store them twice.
        payload.pop("explanations", None)
        cached = {"status": status, "games_analyzed": int(len(df)), "report": _jsonable(payload)}
        # Re-read: a sync may have replaced the report while this one was being built.
        # refresh(), not get(): get() would hand back the copy loaded above, not a newer committed one.
        session.refresh(report)
        current = report.report or {}
        report.report = {**current, "by_queue": {**(current.get("by_queue") or {}), key: cached}}
    return cached


def queue_options(session: Session, puuid: str) -> list[dict[str, Any]]:
    rows = session.scalars(
        select(Match.queue_id)
        .join(PlayerMatch, PlayerMatch.match_id == Match.match_id)
        .where(PlayerMatch.puuid == puuid, PlayerMatch.supported.is_(True))
    ).all()
    return queues.available(int(q or 0) for q in rows)


def _save_report(session: Session, puuid: str, status: str, games: int, payload: dict[str, Any]) -> PlayerReport:
    # Created only after everything is computed, so queries above can't autoflush a half-built row.
    report = session.get(PlayerReport, puuid)
    if report is None:
        report = PlayerReport(puuid=puuid)
        session.add(report)
    report.generated_at = utcnow()
    report.games_analyzed = games
    report.status = status
    report.report = _jsonable(payload)
    return report


def _population_comparison(session: Session, puuid: str, df: pd.DataFrame) -> dict[str, Any] | None:
    from lol_stat_tracker.web import population

    try:
        # Runs while the report row is half-built, so don't let these reads flush it.
        with session.no_autoflush:
            player = session.get(Player, puuid)
            return population.player_comparison(session, df, player.tier if player else None)
    except Exception:
        logger.exception("Population comparison failed for %s", puuid[:8])
        return None


def ensure_playstyle(session: Session, puuid: str, queue: str, report_body: dict[str, Any]) -> dict[str, Any] | None:
    """The playstyle for a stored report, building it now if the report was saved before this version of it.

    Saved back into the stored report (or its per-mode copy), so it's only built once.
    """
    from lol_stat_tracker.web.playstyle import PLAYSTYLE_VERSION

    if "playstyle" in report_body:
        saved = report_body["playstyle"]
        # None means there was nothing to build; an older version is rebuilt so new titles show up straight away.
        if saved is None or saved.get("version") == PLAYSTYLE_VERSION:
            return saved
    key = queues.normalize(queue)
    style = _jsonable(_playstyle(session, puuid, player_frame(session, puuid, None if key == queues.ALL else key)))
    report = session.get(PlayerReport, puuid)
    if report is not None:
        current = dict(report.report or {})
        if key == queues.ALL:
            current["playstyle"] = style
        else:
            by_queue = dict(current.get("by_queue") or {})
            if key in by_queue:
                cached = dict(by_queue[key])
                cached["report"] = {**(cached.get("report") or {}), "playstyle": style}
                by_queue[key] = cached
                current["by_queue"] = by_queue
        report.report = current
    return style


def _playstyle(session: Session, puuid: str, df: pd.DataFrame) -> dict[str, Any] | None:
    """Playstyle wheel, class and titles (see web.playstyle). Never fails the report."""
    from lol_stat_tracker.web import playstyle, population

    try:
        with session.no_autoflush:
            player = session.get(Player, puuid)
            return playstyle.build(df, population.load_benchmarks(session), player.tier if player else None)
    except Exception:
        logger.exception("Playstyle failed for %s", puuid[:8])
        return None


def model_evidence(metrics: dict[str, Any]) -> dict[str, Any]:
    """What the coaching is based on, in a shape the UI can show next to every model-driven number."""
    evaluation = metrics.get("evaluation") or {}
    return {
        "reliability": metrics.get("reliability", "low"),
        "reasons": metrics.get("reliability_reasons", []),
        "games": metrics.get("num_matches", 0),
        "games_tested": evaluation.get("n_scored", 0),
        "method": evaluation.get("method"),
        "model": metrics.get("primary_model"),
        "auc": (evaluation.get("metrics") or {}).get("roc_auc"),
        "accuracy": (evaluation.get("metrics") or {}).get("accuracy"),
        "brier": (evaluation.get("metrics") or {}).get("brier"),
        "baseline_brier": {
            name: (m.get("brier") or {}).get("value") for name, m in (evaluation.get("baselines") or {}).items()
        },
        "calibration": evaluation.get("calibration", []),
    }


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


def recent_matches(session: Session, puuid: str, limit: int = 20, queue: str | None = None) -> list[dict[str, Any]]:
    query = select(PlayerMatch).where(PlayerMatch.puuid == puuid, PlayerMatch.supported.is_(True))
    wanted = queues.queue_ids(queue)
    if wanted is not None:
        query = query.join(Match, Match.match_id == PlayerMatch.match_id).where(Match.queue_id.in_(sorted(wanted)))
    links = session.scalars(query.order_by(PlayerMatch.game_end_ms.desc()).limit(limit)).all()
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
        "vision_per_min",
        "kill_participation",
        "gold_diff_10",
        "cs_diff_10",
        "xp_diff_10",
        "gold_diff_15",
        "deaths_before_15",
    )
    from lol_stat_tracker.web import game_tags

    return [
        {
            **{k: (link.features or {}).get(k) for k in keys},
            "tags": game_tags.tags(link.features),
            "achievements": [_badge(key) for key in achievements.rarest_first(session, link.achievements or [])],
        }
        for link in links
    ]


def _badge(key: str) -> dict[str, str]:
    a = achievements.BY_KEY[key]
    return {"key": a.key, "name": a.name, "text": a.text, "category": a.category}


# Champions with fewer games than this are not tagged comfort/needs practice.
MIN_CHAMPION_GAMES_FOR_TAG = 3


def champion_stats(session: Session, puuid: str, queue: str | None = None) -> list[dict[str, Any]]:
    """Per-champion aggregates with simple comfort / needs-practice tags relative to the player's own average."""
    df = player_frame(session, puuid, queue)
    if df.empty:
        return []
    overall_wr = float(df["win"].mean())
    grouped = df.groupby("champion")
    rows: list[dict[str, Any]] = []
    for champion, g in grouped:
        games = int(len(g))
        win_rate = float(g["win"].mean())
        tag = None
        if games >= MIN_CHAMPION_GAMES_FOR_TAG:
            if win_rate >= overall_wr + 0.1:
                tag = "comfort"
            elif win_rate <= overall_wr - 0.1:
                tag = "needs_practice"
        roles = g["role"].value_counts()
        rows.append(
            {
                "champion": str(champion),
                "games": games,
                "wins": int(g["win"].sum()),
                "win_rate": win_rate,
                "main_role": str(roles.index[0]) if not roles.empty else None,
                "avg_kda": float(g["kda"].mean()),
                "avg_cs_per_min": float(g["cs_per_min"].mean()),
                "avg_damage_per_min": float(g["damage_per_min"].mean()),
                "avg_gold_diff_10": float(g["gold_diff_10"].mean()) if "gold_diff_10" in g else None,
                "tag": tag,
            }
        )
    rows.sort(key=lambda r: (-r["games"], r["champion"]))
    return _jsonable(rows)


def match_detail(
    session: Session, puuid: str, match_id: str, win_model_min_games: int = winprob.MIN_GAMES
) -> dict[str, Any] | None:
    """Scoreboard, the player's feature row, and per-minute lane/team curves plus key events from the timeline."""
    link = session.get(PlayerMatch, (puuid, match_id))
    match = session.get(Match, match_id)
    if link is None or match is None:
        return None
    payload = unpack(match.payload) or {}
    timeline = unpack(match.timeline)
    info = payload.get("info", {})
    participants = info.get("participants", [])
    target, participant_id, opponent_id, resolution, *_ = _participant_lookup(
        participants, puuid, timeline_payload=timeline
    )
    # A closest-CS guess when nobody on the enemy team shares the player's role (missing roles, lane swaps).
    opponent_estimated = resolution == "timeline_lane_proxy"
    team_id = int(target.get("teamId", 0)) if target else 0

    scoreboard = [
        {
            "participant_id": int(p.get("participantId", 0)),
            "is_player": p.get("puuid") == puuid,
            "is_opponent": int(p.get("participantId", 0)) == opponent_id,
            "riot_id": f"{p.get('riotIdGameName') or p.get('summonerName') or '?'}#{p.get('riotIdTagline') or ''}".rstrip(
                "#"
            ),
            "team_id": int(p.get("teamId", 0)),
            "win": bool(p.get("win")),
            "champion": p.get("championName"),
            "role": p.get("teamPosition") or p.get("individualPosition") or "",
            "kills": int(p.get("kills", 0)),
            "deaths": int(p.get("deaths", 0)),
            "assists": int(p.get("assists", 0)),
            "cs": int(p.get("totalMinionsKilled", 0)) + int(p.get("neutralMinionsKilled", 0)),
            "gold": int(p.get("goldEarned", 0)),
            "damage": int(p.get("totalDamageDealtToChampions", 0)),
            "vision_score": int(p.get("visionScore", 0)),
            "items": [int(p.get(f"item{i}", 0)) for i in range(7)],
        }
        for p in participants
    ]

    return _jsonable(
        {
            "match_id": match_id,
            "queue_id": match.queue_id,
            "game_end_ms": match.game_end_ms,
            "duration_min": (link.features or {}).get("duration_min"),
            "player": (link.features or {}),
            "team_id": team_id,
            "opponent_estimated": opponent_estimated,
            "scoreboard": scoreboard,
            "timeline": _timeline_series(timeline, participant_id, opponent_id, team_id, participants),
            "explanation": _explanation(session, puuid, match_id),
            "win_probability": _win_probability(
                session, timeline, participants, team_id, participant_id, win_model_min_games
            ),
        }
    )


def _explanation(session: Session, puuid: str, match_id: str) -> dict[str, Any] | None:
    report = session.get(PlayerReport, puuid)
    return ((report.report or {}).get("explanations") or {}).get(match_id) if report else None


def _win_probability(
    session: Session,
    timeline: dict[str, Any] | None,
    participants: list[dict[str, Any]],
    team_id: int,
    participant_id: int,
    min_games: int,
) -> dict[str, Any]:
    loaded = ml_jobs.load_win_probability(session)
    if loaded is None:
        return {"available": False, "games_cached": ml_jobs.timeline_game_count(session), "games_needed": min_games}
    if not timeline or not participant_id:
        return {"available": False, "reason": "no_timeline"}
    model, row = loaded
    curve = winprob.game_curve(model, timeline, participants, team_id, participant_id)
    metrics = row.metrics or {}
    return {
        "available": True,
        **curve,
        "turning_points": winprob.turning_points(model, timeline, participants, team_id, participant_id),
        "model": {
            "games": row.n_games,
            "trained_at": row.trained_at,
            "kind": metrics.get("model"),
            "brier": (metrics.get("metrics") or {}).get("brier"),
            "auc": (metrics.get("metrics") or {}).get("roc_auc"),
            "calibration_error": metrics.get("calibration_error"),
        },
    }


def _timeline_series(
    timeline: dict[str, Any] | None,
    participant_id: int,
    opponent_id: int | None,
    team_id: int,
    participants: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not timeline:
        return None
    team_of = {int(p.get("participantId", 0)): int(p.get("teamId", 0)) for p in participants}
    frames = timeline.get("info", {}).get("frames", [])
    series = []
    events = []
    for frame in frames:
        minute = round(int(frame.get("timestamp", 0)) / 60_000, 1)
        pf = frame.get("participantFrames", {})

        def stats(pid: int | None, pf=pf) -> dict[str, float]:
            f = pf.get(str(pid), {}) if pid else {}
            return {
                "gold": float(f.get("totalGold", 0)),
                "xp": float(f.get("xp", 0)),
                "cs": float(f.get("minionsKilled", 0)) + float(f.get("jungleMinionsKilled", 0)),
            }

        me, opp = stats(participant_id), stats(opponent_id)
        team_gold = sum(float(f.get("totalGold", 0)) for k, f in pf.items() if team_of.get(int(k)) == team_id)
        enemy_gold = sum(float(f.get("totalGold", 0)) for k, f in pf.items() if team_of.get(int(k), team_id) != team_id)
        series.append(
            {
                "minute": minute,
                "gold": me["gold"],
                "xp": me["xp"],
                "cs": me["cs"],
                "gold_diff": me["gold"] - opp["gold"] if opponent_id else None,
                "xp_diff": me["xp"] - opp["xp"] if opponent_id else None,
                "cs_diff": me["cs"] - opp["cs"] if opponent_id else None,
                "team_gold_diff": team_gold - enemy_gold,
            }
        )
        for ev in frame.get("events", []):
            kind = ev.get("type")
            t = round(int(ev.get("timestamp", 0)) / 60_000, 2)
            if kind == "CHAMPION_KILL":
                assists = ev.get("assistingParticipantIds") or []
                if ev.get("killerId") == participant_id:
                    events.append({"minute": t, "type": "kill"})
                elif ev.get("victimId") == participant_id:
                    events.append({"minute": t, "type": "death"})
                elif participant_id in assists:
                    events.append({"minute": t, "type": "assist"})
            elif kind == "ELITE_MONSTER_KILL":
                events.append(
                    {
                        "minute": t,
                        "type": str(ev.get("monsterType", "MONSTER")).lower(),
                        "ally": int(ev.get("killerTeamId", 0)) == team_id,
                    }
                )
            elif kind == "BUILDING_KILL":
                # teamId is the team that LOST the building.
                events.append(
                    {
                        "minute": t,
                        "type": "tower" if ev.get("buildingType") == "TOWER_BUILDING" else "inhibitor",
                        "ally": int(ev.get("teamId", 0)) != team_id,
                    }
                )
    return {"series": series, "events": events, "has_opponent": opponent_id is not None}


# ---------------------------------------------------------------------------
# Throws: the costliest plays across recent games
# ---------------------------------------------------------------------------

# A loss where the team's win chance reached this is a game that was thrown, not one that was never there.
THROWN_PEAK = 0.65

THROW_PATTERNS = {
    "caught_alone": "Caught alone",
    "before_objective": "Died before an enemy objective",
    "first_down": "Went down first in a fight",
    "other": "Died in a lost fight",
}


def _throw_pattern(play: dict[str, Any]) -> str:
    if play["caught_alone"]:
        return "caught_alone"
    if play["enemy_objectives"] and any(k != "tower" for k in play["enemy_objectives"]):
        return "before_objective"
    if play["you_died"]:
        return "first_down"
    return "other" if not play["dead_before"] else "before_objective"


def throws(session: Session, puuid: str, games: int = 20, queue: str | None = None) -> dict[str, Any]:
    """The plays that cost the most win chance across the player's last `games` games, and which were theirs."""
    loaded = ml_jobs.load_win_probability(session)
    if loaded is None:
        return {
            "available": False,
            "games_cached": ml_jobs.timeline_game_count(session),
            "games_needed": winprob.MIN_GAMES,
        }
    model, _ = loaded
    query = (
        select(PlayerMatch, Match)
        .join(Match, Match.match_id == PlayerMatch.match_id)
        .where(PlayerMatch.puuid == puuid, PlayerMatch.supported.is_(True), Match.timeline.is_not(None))
    )
    wanted = queues.queue_ids(queue)
    if wanted is not None:
        query = query.where(Match.queue_id.in_(sorted(wanted)))
    rows = session.execute(query.order_by(PlayerMatch.game_end_ms.desc()).limit(games)).all()

    per_game: list[dict[str, Any]] = []
    yours: list[dict[str, Any]] = []
    all_costly = 0.0
    for link, match in rows:
        payload = unpack(match.payload) or {}
        timeline = unpack(match.timeline) or {}
        participants = payload.get("info", {}).get("participants", [])
        me = next((p for p in participants if p.get("puuid") == puuid), None)
        if me is None:
            continue
        team_id, pid = int(me.get("teamId", 0)), int(me.get("participantId", 0))
        try:
            tp = winprob.turning_points(model, timeline, participants, team_id, pid)
        except Exception:
            logger.exception("Turning points failed for %s", match.match_id)
            continue
        features = link.features or {}
        win = bool(me.get("win"))
        peak = (tp.get("peak") or {}).get("win_prob")
        costly = tp["costly"]
        all_costly += sum(p["swing"] for p in costly)
        mine = [p for p in costly if p["fault"] == "you"]
        game = {
            "match_id": match.match_id,
            "queue_id": match.queue_id,
            "game_end_ms": match.game_end_ms,
            "champion": me.get("championName"),
            "role": features.get("role"),
            "win": win,
            "peak": tp.get("peak"),
            "thrown": (not win) and peak is not None and peak >= THROWN_PEAK,
            "your_cost": round(sum(p["swing"] for p in mine), 4),
            "worst": costly[0] if costly else None,
        }
        per_game.append(game)
        for p in mine:
            yours.append(
                {
                    **p,
                    "pattern": _throw_pattern(p),
                    "match_id": match.match_id,
                    "champion": game["champion"],
                    "win": win,
                    "game_end_ms": match.game_end_ms,
                }
            )

    counts: dict[str, dict[str, float]] = {}
    for p in yours:
        c = counts.setdefault(p["pattern"], {"count": 0, "cost": 0.0})
        c["count"] += 1
        c["cost"] += p["swing"]
    patterns = sorted(
        (
            {"key": k, "label": THROW_PATTERNS[k], "count": int(v["count"]), "cost": round(v["cost"], 4)}
            for k, v in counts.items()
        ),
        key=lambda x: x["cost"],
    )
    your_total = sum(p["swing"] for p in yours)
    n = len(per_game)
    return _jsonable(
        {
            "available": True,
            "games": n,
            "losses": sum(1 for g in per_game if not g["win"]),
            "thrown": sum(1 for g in per_game if g["thrown"]),
            "thrown_peak": THROWN_PEAK,
            "your_plays": len(yours),
            "your_cost_per_game": round(your_total / n, 4) if n else None,
            "your_share": round(your_total / all_costly, 4) if all_costly < 0 else None,
            "patterns": patterns,
            "worst": sorted(yours, key=lambda p: p["swing"])[:6],
            "per_game": per_game,
        }
    )


# ---------------------------------------------------------------------------
# Matchup pool
# ---------------------------------------------------------------------------


def _opponent_champion(payload: dict[str, Any], opponent_id: int) -> str | None:
    for p in (payload.get("info") or {}).get("participants", []):
        if int(p.get("participantId", 0) or 0) == opponent_id:
            return p.get("championName") or None
    return None


def matchup_pool(
    session: Session, puuid: str, queue: str | None = None, role: str | None = None, lp: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Your record and averages against each lane opponent champion. Role is your role in the game.

    The opponent is the enemy in your role; in games where nobody shared your role it's a best guess (closest CS at
    10 minutes) and the game is counted as `estimated`. `lp` maps match_id -> {"lp": change, "estimated": bool}.
    """
    query = (
        select(PlayerMatch.features, Match.payload)
        .join(Match, Match.match_id == PlayerMatch.match_id)
        .where(PlayerMatch.puuid == puuid, PlayerMatch.supported.is_(True), PlayerMatch.features.is_not(None))
    )
    wanted = queues.queue_ids(queue)
    if wanted is not None:
        query = query.where(Match.queue_id.in_(sorted(wanted)))
    rows = []
    roles: dict[str, int] = {}
    for features, blob in session.execute(query).all():
        f = features or {}
        game_role = str(f.get("role") or "UNKNOWN")
        roles[game_role] = roles.get(game_role, 0) + 1
        if role and game_role != role:
            continue
        opponent_id = int(f.get("opponent_participant_id_used") or 0)
        if not opponent_id:
            continue
        champ = _opponent_champion(unpack(blob) or {}, opponent_id)
        if not champ:
            continue
        rows.append({**f, "opponent": champ, "_estimated": f.get("diff_reference") != "role_match"})
    if not rows:
        return {"matchups": [], "roles": _role_list(roles), "games": 0}

    df = pd.DataFrame(rows)
    out = []
    for champ, g in df.groupby("opponent"):
        games = int(len(g))
        kills, deaths, assists = (
            float(pd.to_numeric(g[c], errors="coerce").mean()) for c in ("kills", "deaths", "assists")
        )
        lp_values = [lp[m] for m in g["match_id"] if lp and m in lp]

        def mean(col: str, g=g) -> float | None:
            if col not in g:
                return None
            values = pd.to_numeric(g[col], errors="coerce").dropna()
            return float(values.mean()) if len(values) else None

        out.append(
            {
                "opponent": str(champ),
                "games": games,
                "wins": int(g["win"].sum()),
                "win_rate": float(g["win"].mean()),
                "kills": kills,
                "deaths": deaths,
                "assists": assists,
                "kda": (kills + assists) / max(deaths, 1.0),
                "cs_per_min": mean("cs_per_min"),
                "damage_per_min": mean("damage_per_min"),
                "kill_participation": mean("kill_participation"),
                "cs_diff_15": mean("cs_diff_15"),
                "gold_diff_15": mean("gold_diff_15"),
                "estimated_games": int(g["_estimated"].sum()),
                "lp": sum(v["lp"] for v in lp_values) if lp_values else None,
                "lp_games": len(lp_values),
                "lp_estimated": any(v["estimated"] for v in lp_values),
                "your_champions": {str(k): int(v) for k, v in g["champion"].value_counts().head(3).items()},
                "match_ids": [str(m) for m in g.sort_values("timestamp", ascending=False)["match_id"].head(5).tolist()],
            }
        )
    out.sort(key=lambda r: (-r["games"], -r["win_rate"], r["opponent"]))
    return _jsonable({"matchups": out, "roles": _role_list(roles), "games": int(len(df))})


def _role_list(counts: dict[str, int]) -> list[dict[str, Any]]:
    order = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
    return [{"role": r, "games": counts[r]} for r in sorted(counts, key=lambda r: order.index(r) if r in order else 9)]
