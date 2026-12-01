"""Training and loading the shared models that learn from every cached game."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from lol_stat_tracker.features import is_supported_match
from lol_stat_tracker.ml import registry, winprob
from lol_stat_tracker.web.models import Match, unpack

logger = logging.getLogger(__name__)

# Retrain once the number of usable games has grown this much since the active model was trained.
RETRAIN_GROWTH = 1.25


def timeline_game_count(session: Session) -> int:
    return int(session.scalar(select(func.count()).select_from(Match).where(Match.timeline.is_not(None))) or 0)


def iter_timeline_games(session: Session, limit: int) -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
    query = (
        select(Match.match_id, Match.payload, Match.timeline)
        .where(Match.timeline.is_not(None))
        .order_by(Match.game_end_ms.desc())
        .limit(limit)
        .execution_options(yield_per=100)
    )
    for match_id, payload_blob, timeline_blob in session.execute(query):
        payload = unpack(payload_blob) or {}
        if not is_supported_match(payload):
            continue
        yield match_id, payload, unpack(timeline_blob) or {}


def needs_training(session: Session, min_games: int) -> bool:
    count = timeline_game_count(session)
    if count < min_games:
        return False
    row = registry.active_row(session, winprob.MODEL_NAME, winprob.STATE_VERSION)
    if row is None:
        return True
    # Compare with how many games were cached when it last trained, not how many it used: training is capped at
    # max_games, so the used count stops growing while the cache keeps going.
    cached_then = int((row.metrics or {}).get("cached_games") or row.n_games)
    return count >= cached_then * RETRAIN_GROWTH


def train_win_probability(session: Session, max_games: int) -> registry.MLModel | None:
    cached = timeline_game_count(session)
    frame = winprob.training_rows(iter_timeline_games(session, max_games))
    games = int(frame["match_id"].nunique()) if not frame.empty else 0
    if games < 10:
        return None
    model, metrics = winprob.evaluate_and_fit(frame)
    metrics["cached_games"] = cached
    row = registry.save_model(session, winprob.MODEL_NAME, model, winprob.STATE_VERSION, games, metrics)
    logger.info("Trained win-probability model on %d games: %s", games, metrics["metrics"]["brier"])
    return row


def maybe_train_win_probability(session_scope, min_games: int, max_games: int) -> bool:
    """Called by the worker between sync jobs. Returns True if a new model was stored."""
    with session_scope() as session:
        if not needs_training(session, min_games):
            return False
    with session_scope() as session:
        return train_win_probability(session, max_games) is not None


def load_win_probability(session: Session) -> tuple[winprob.WinProbabilityModel, registry.MLModel] | None:
    return registry.load_active(session, winprob.MODEL_NAME, winprob.STATE_VERSION)
