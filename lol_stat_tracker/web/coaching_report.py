"""Builds the coaching section of a player's report from their games, their own model and the population models."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from lol_stat_tracker import coaching
from lol_stat_tracker.ml import population, registry
from lol_stat_tracker.train import FEATURE_COLS, TrainedModels, ensure_feature_columns

logger = logging.getLogger(__name__)

# A role model must clear this lower bound on held-out AUC (and beat the gold baseline) before it drives advice.
MIN_TRUSTED_AUC_LOW = 0.55


def trusted_role_models(session: Session) -> dict[str, Any]:
    """{role: (pipeline, metrics)} for the population role models that passed their tests."""
    loaded = registry.load_active(session, population.MODEL_NAME, population.POPULATION_VERSION)
    if loaded is None:
        return {}
    models, row = loaded
    out = {}
    for role, model in models.items():
        m = ((row.metrics or {}).get("roles") or {}).get(role) or {}
        auc_low = ((m.get("metrics") or {}).get("roc_auc") or {}).get("low")
        if m.get("beats_baseline") and (auc_low or 0) > MIN_TRUSTED_AUC_LOW:
            out[role] = (model, m)
    return out


def _population_predict(model: Any) -> Callable[[pd.DataFrame], np.ndarray]:
    def predict(frame: pd.DataFrame) -> np.ndarray:
        prepared = population.prepare(frame.assign(win=frame.get("win", 0)))
        return model.predict_proba(prepared[population.POPULATION_FEATURES])[:, 1]

    return predict


def _personal_predict(model: Any) -> Callable[[pd.DataFrame], np.ndarray]:
    def predict(frame: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(ensure_feature_columns(frame)[FEATURE_COLS])[:, 1]

    return predict


def _typical(comparison: dict[str, Any] | None, df: pd.DataFrame) -> dict[str, float]:
    """Typical value of each stat for 'you vs typical' in explanations: rank median if known, else the player's own."""
    typical = {}
    for col in df.columns:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.notna().any():
            typical[col] = float(values.median())
    for s in (comparison or {}).get("stats", []):
        typical[s["stat"]] = s["median"]
    return typical


def explanations(
    df: pd.DataFrame,
    role_models: dict[str, Any],
    trained: TrainedModels | None,
    comparison: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """match_id -> what helped and hurt the player's win chance in that game, from the best trusted model."""
    out: dict[str, dict[str, Any]] = {}
    if df.empty or "match_id" not in df:
        return out
    typical = _typical(comparison, df)
    personal_ok = trained is not None and trained.metrics.get("reliability") in {"moderate", "high"}
    roles = df["role"] if "role" in df else pd.Series(["UNKNOWN"] * len(df))
    for role, games in df.groupby(roles):
        if role in role_models:
            model, _ = role_models[role]
            prepared = population.prepare(games)
            names, contrib = coaching.contributions_lightgbm(model, prepared[population.POPULATION_FEATURES])
            source = "population"
        elif personal_ok and trained.metrics.get("primary_model") == "logistic":
            frame = ensure_feature_columns(df)[FEATURE_COLS]
            names, contrib = coaching.contributions_linear(
                trained.model, ensure_feature_columns(games)[FEATURE_COLS], frame
            )
            source = "personal"
        elif personal_ok and trained.metrics.get("primary_model") == "lightgbm":
            names, contrib = coaching.contributions_lightgbm(trained.model, ensure_feature_columns(games)[FEATURE_COLS])
            source = "personal"
        else:
            continue
        for match_id, factors in zip(
            games["match_id"], coaching.explain_games(names, contrib, games, typical), strict=True
        ):
            out[str(match_id)] = {"source": source, **factors}
    return out


def build(
    session: Session,
    df: pd.DataFrame,
    trained: TrainedModels | None,
    comparison: dict[str, Any] | None,
    evidence: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Returns (coaching payload, per-game explanations)."""
    role_models = trusted_role_models(session)
    main_role = (
        comparison["role"] if comparison else (str(df["role"].mode().iloc[0]) if "role" in df and len(df) else None)
    )
    role_games = df[df["role"] == main_role] if main_role and "role" in df else df

    drivers: dict[str, float] = {}
    predict = None
    model_source = None
    adjustment = None
    if main_role in role_models:
        model, metrics = role_models[main_role]
        raw = {d["feature"]: d["importance"] for d in metrics.get("drivers", [])}
        model_source = "population"
        predict = _population_predict(model)
        if len(role_games) >= 15:
            adjustment = coaching.personal_adjustment(role_games["win"].astype(int).to_numpy(), predict(role_games))
    elif trained is not None and trained.metrics.get("reliability") in {"moderate", "high"}:
        raw = {d["feature"]: d["importance"] for d in trained.metrics.get("feature_importance", [])}
        model_source = "personal"
        predict = _personal_predict(trained.model)
    else:
        raw = {}
    if raw:
        top = max(raw.values()) or 1.0
        drivers = {k: v / top for k, v in raw.items()}

    items = coaching.what_ifs(predict, role_games.tail(30), comparison) if predict is not None else []
    payload = coaching.build(df, comparison, drivers, adjustment, items, evidence, model_source)
    try:
        per_game = explanations(df, role_models, trained, comparison)
    except Exception:
        logger.exception("Per-game explanations failed")
        per_game = {}
    return payload, per_game
