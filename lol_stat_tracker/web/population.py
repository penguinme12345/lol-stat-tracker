"""Population data for the shared models: per-participant feature rows, and training the role models."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from lol_stat_tracker.features import _extract_row, is_supported_match
from lol_stat_tracker.ml import population, registry
from lol_stat_tracker.web.models import FEATURE_VERSION, Match, ParticipantGame, unpack

logger = logging.getLogger(__name__)

# Retrain the role models once the population has grown this much since the last training.
RETRAIN_GROWTH = 1.25


def extract_participants(session: Session, match: Match) -> int:
    """Store a feature row for each of the ten players in a cached game. Returns rows written."""
    payload = unpack(match.payload) or {}
    match.participants_extracted = True
    if not is_supported_match(payload) or match.timeline is None:
        return 0
    timeline = unpack(match.timeline)
    written = 0
    for participant in payload.get("info", {}).get("participants", []):
        puuid = participant.get("puuid")
        if not puuid:
            continue
        row = _extract_row(payload, puuid, timeline_payload=timeline)
        if not row:
            continue
        session.merge(
            ParticipantGame(
                match_id=match.match_id,
                puuid=puuid,
                role=str(row.get("role") or "UNKNOWN"),
                tier=match.rank_tier,
                win=bool(row.get("win")),
                game_end_ms=match.game_end_ms,
                features=_plain(row),
                feature_version=FEATURE_VERSION,
            )
        )
        written += 1
    return written


def mark_stale(session: Session) -> int:
    """Queue games whose stored rows came from an older feature extraction to be extracted again."""
    stale = select(ParticipantGame.match_id).where(ParticipantGame.feature_version != FEATURE_VERSION).distinct()
    result = session.execute(
        update(Match)
        .where(Match.participants_extracted.is_(True), Match.match_id.in_(stale))
        .values(participants_extracted=False)
        .execution_options(synchronize_session=False)
    )
    return int(result.rowcount or 0)


def extract_pending(session: Session, limit: int = 50) -> int:
    """Extract rows for cached games that haven't been processed yet. Returns games processed."""
    matches = session.scalars(
        select(Match).where(Match.participants_extracted.is_(False), Match.timeline.is_not(None)).limit(limit)
    ).all()
    for match in matches:
        extract_participants(session, match)
    return len(matches)


def population_size(session: Session) -> int:
    return int(session.scalar(select(func.count()).select_from(ParticipantGame)) or 0)


def load_frame(session: Session, max_rows: int) -> pd.DataFrame:
    rows = session.execute(
        select(
            ParticipantGame.match_id,
            ParticipantGame.role,
            ParticipantGame.tier,
            ParticipantGame.win,
            ParticipantGame.features,
        )
        .where(ParticipantGame.feature_version == FEATURE_VERSION)
        .order_by(ParticipantGame.game_end_ms.desc())
        .limit(max_rows)
    ).all()
    records = [
        {**(features or {}), "match_id": m, "role": role, "tier": tier, "win": int(win)}
        for m, role, tier, win, features in rows
    ]
    return pd.DataFrame(records)


def needs_training(session: Session, min_rows: int) -> bool:
    size = population_size(session)
    if size < min_rows:
        return False
    row = registry.active_row(session, population.BENCHMARK_NAME, population.POPULATION_VERSION)
    if row is None:
        return True
    # Training reads at most max_rows, so compare with the stored total at training time, not the rows used.
    stored_then = int((row.metrics or {}).get("stored_rows") or row.n_games)
    return size >= stored_then * RETRAIN_GROWTH


def train(session: Session, max_rows: int) -> bool:
    stored = population_size(session)
    frame = load_frame(session, max_rows)
    if frame.empty:
        return False
    benchmarks = population.build_benchmarks(frame)
    registry.save_model(
        session,
        population.BENCHMARK_NAME,
        benchmarks,
        population.POPULATION_VERSION,
        int(len(frame)),
        {"buckets": {k: v["rows"] for k, v in benchmarks["buckets"].items()}, "stored_rows": stored},
    )
    models, metrics = population.fit_role_models(frame)
    if models:
        registry.save_model(
            session, population.MODEL_NAME, models, population.POPULATION_VERSION, int(len(frame)), metrics
        )
    logger.info(
        "Population: %d rows, benchmarks for %d buckets, role models %s",
        len(frame),
        len(benchmarks["buckets"]),
        sorted(models),
    )
    return True


def maybe_train(session_scope, min_rows: int, max_rows: int) -> bool:
    with session_scope() as session:
        if not needs_training(session, min_rows):
            return False
    with session_scope() as session:
        return train(session, max_rows)


def load_benchmarks(session: Session) -> dict[str, Any] | None:
    loaded = registry.load_active(session, population.BENCHMARK_NAME, population.POPULATION_VERSION)
    return loaded[0] if loaded else None


def player_comparison(session: Session, player_games: pd.DataFrame, tier: str | None) -> dict[str, Any] | None:
    """'You vs. players at your rank' for the player's most played role, plus what wins games in that role."""
    loaded = registry.load_active(session, population.BENCHMARK_NAME, population.POPULATION_VERSION)
    if loaded is None or player_games.empty or "role" not in player_games:
        return None
    benchmarks, _ = loaded
    role = str(player_games["role"].value_counts().index[0])
    comparison = population.compare_player(benchmarks, player_games, role, tier)
    if comparison is None:
        return None
    role_models = registry.active_row(session, population.MODEL_NAME, population.POPULATION_VERSION)
    role_metrics = ((role_models.metrics or {}).get("roles") or {}).get(role) if role_models else None
    auc_low = ((role_metrics or {}).get("metrics") or {}).get("roc_auc", {}).get("low")
    # Only explain what decides games when the role model has shown it actually predicts them.
    if role_metrics and role_metrics.get("trained") and role_metrics.get("beats_baseline") and (auc_low or 0) > 0.55:
        comparison["role_model"] = {
            "games": role_metrics.get("games"),
            "auc": (role_metrics.get("metrics") or {}).get("roc_auc"),
            "beats_baseline": role_metrics.get("beats_baseline"),
            "calibration_error": role_metrics.get("calibration_error"),
            "drivers": role_metrics.get("drivers", [])[:8],
        }
    return comparison


def _plain(row: dict[str, Any]) -> dict[str, Any]:
    from lol_stat_tracker.jsonsafe import jsonable as _jsonable

    return _jsonable(row)
