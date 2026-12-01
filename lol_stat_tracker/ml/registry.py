"""Model registry: trained models stored in the database with their metrics and feature version.

Every web instance loads the active model from the same table, so a model trained by the worker is picked up by
all request handlers without shipping files around. Loaded models are cached per process by row id.
"""

from __future__ import annotations

import io
import threading
import zlib
from typing import Any

import joblib
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from lol_stat_tracker.web.models import MLModel

# name -> (row id, model). Only the newest version of each model is kept in memory.
_cache: dict[str, tuple[int, Any]] = {}
_cache_lock = threading.Lock()


def dumps(model: Any) -> bytes:
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    return zlib.compress(buffer.getvalue(), level=6)


def loads(blob: bytes) -> Any:
    return joblib.load(io.BytesIO(zlib.decompress(blob)))


def save_model(
    session: Session, name: str, model: Any, feature_version: int, n_games: int, metrics: dict[str, Any]
) -> MLModel:
    """Store a new version and make it the active one for `name`."""
    session.execute(update(MLModel).where(MLModel.name == name).values(active=False))
    row = MLModel(
        name=name, feature_version=feature_version, n_games=n_games, metrics=metrics, blob=dumps(model), active=True
    )
    session.add(row)
    session.flush()
    return row


def active_row(session: Session, name: str, feature_version: int | None = None) -> MLModel | None:
    query = select(MLModel).where(MLModel.name == name, MLModel.active.is_(True))
    if feature_version is not None:
        query = query.where(MLModel.feature_version == feature_version)
    return session.scalars(query.order_by(MLModel.id.desc()).limit(1)).first()


def load_active(session: Session, name: str, feature_version: int | None = None) -> tuple[Any, MLModel] | None:
    row = active_row(session, name, feature_version)
    if row is None:
        return None
    with _cache_lock:
        cached = _cache.get(name)
        if cached is None or cached[0] != row.id:
            cached = (row.id, loads(row.blob))
            _cache[name] = cached
    return cached[1], row


def history(session: Session, name: str, limit: int = 10) -> list[dict[str, Any]]:
    rows = session.scalars(select(MLModel).where(MLModel.name == name).order_by(MLModel.id.desc()).limit(limit)).all()
    return [
        {
            "id": r.id,
            "trained_at": r.trained_at,
            "n_games": r.n_games,
            "feature_version": r.feature_version,
            "active": r.active,
            "metrics": r.metrics,
        }
        for r in rows
    ]
