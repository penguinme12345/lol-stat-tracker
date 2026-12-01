"""Model training and artifact persistence (v4 architecture)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lol_stat_tracker.config import (
    EARLY_METRICS_PATH,
    EARLY_MODEL_PATH,
    MATCHES_CSV_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RF_BASELINE_MODEL_PATH,
    ensure_directories,
)
from lol_stat_tracker.ml.evaluation import evaluate, out_of_fold_predictions, time_series_folds

TARGET_COL = "win"
CATEGORICAL_COLS = {"champion", "role", "diff_reference", "opponent_resolution_quality"}
FEATURE_COLS = [
    "duration_min",
    "champion",
    "role",
    "diff_reference",
    "opponent_resolution_quality",
    "kills",
    "deaths",
    "assists",
    "kda",
    "cs_total",
    "cs_per_min",
    "damage_to_champions",
    "damage_per_min",
    "gold_earned",
    "gold_per_min",
    "vision_score",
    "vision_per_min",
    "kill_participation",
    "team_damage_share",
    "gold_5",
    "xp_5",
    "cs_5",
    "gold_10",
    "xp_10",
    "cs_10",
    "gold_15",
    "xp_15",
    "cs_15",
    "gold_diff_5",
    "xp_diff_5",
    "cs_diff_5",
    "gold_diff_10",
    "xp_diff_10",
    "cs_diff_10",
    "gold_diff_15",
    "xp_diff_15",
    "cs_diff_15",
    "level_diff_15",
    "gold_diff_5_to_10",
    "gold_diff_10_to_15",
    "xp_diff_5_to_10",
    "xp_diff_10_to_15",
    "cs_diff_5_to_10",
    "cs_diff_10_to_15",
    "level_diff_10",
    "ahead_at_10",
    "ahead_at_15",
    "behind_at_10",
    "behind_at_15",
    "first_blood_participation",
    "first_death_time_min",
    "deaths_before_15",
    "deaths_before_dragon_60s",
    "deaths_before_herald_60s",
    "deaths_before_baron_60s",
    "late_game_deaths_post20",
    "death_rate_after_15",
    "time_to_first_tower_min",
    "damage_per_gold",
    "damage_share",
    "gold_share",
    "kill_share",
    "solo_kills",
    "kills_near_enemy_turret",
    "multikill_score",
    "vision_control_ratio",
    "control_wards_per_game",
    "dragon_participation_rate",
    "baron_participation_rate",
    "turret_participation_rate",
    "plate_control_pct",
    "aggression_index",
    "farming_discipline_index",
    "objective_discipline_index",
    "clutch_index",
]

EARLY_FEATURE_COLS = [
    "champion",
    "role",
    "diff_reference",
    "opponent_resolution_quality",
    "gold_5",
    "xp_5",
    "cs_5",
    "gold_10",
    "xp_10",
    "cs_10",
    "gold_15",
    "xp_15",
    "cs_15",
    "gold_diff_5",
    "xp_diff_5",
    "cs_diff_5",
    "gold_diff_10",
    "xp_diff_10",
    "cs_diff_10",
    "level_diff_10",
    "ahead_at_10",
    "behind_at_10",
    "first_blood_participation",
    "first_death_time_min",
    "deaths_before_15",
    "deaths_before_dragon_60s",
    "deaths_before_herald_60s",
    "time_to_first_tower_min",
]


def _load_matches(path: Path | None = None) -> pd.DataFrame:
    path = path or MATCHES_CSV_PATH
    if not path.exists():
        raise ValueError("Dataset not found. Run build-dataset first.")
    df = pd.read_csv(path).sort_values("timestamp").reset_index(drop=True)
    for col in set(FEATURE_COLS + EARLY_FEATURE_COLS):
        if col not in df.columns:
            df[col] = "UNKNOWN" if col in CATEGORICAL_COLS else 0.0
    return df


MIN_MATCHES_TO_TRAIN = 20


@dataclass
class TrainedModels:
    model: Pipeline
    rf_baseline: Pipeline
    early_model: Pipeline
    metrics: dict[str, Any]
    early_metrics: dict[str, Any]


def train_win_model() -> str:
    ensure_directories()
    trained = fit_models(_load_matches())
    joblib.dump(trained.model, MODEL_PATH)
    joblib.dump(trained.rf_baseline, RF_BASELINE_MODEL_PATH)
    joblib.dump(trained.early_model, EARLY_MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(trained.metrics, indent=2), encoding="utf-8")
    EARLY_METRICS_PATH.write_text(json.dumps(trained.early_metrics, indent=2), encoding="utf-8")
    return str(METRICS_PATH)


def ensure_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in set(FEATURE_COLS + EARLY_FEATURE_COLS):
        if col not in df.columns:
            df[col] = "UNKNOWN" if col in CATEGORICAL_COLS else 0.0
    return df


def _preprocess(features: list[str], scale: bool) -> ColumnTransformer:
    categorical = [c for c in features if c in CATEGORICAL_COLS]
    numeric = [c for c in features if c not in CATEGORICAL_COLS]
    num_step: Any = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    if not scale:
        num_step = SimpleImputer(strategy="median")
    return ColumnTransformer(
        transformers=[
            ("num", num_step, numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=3), categorical),
        ]
    )


def make_logistic(features: list[str], c: float = 0.1) -> Callable[[], Pipeline]:
    """Strongly regularized logistic regression: the right default for tens of games."""

    def factory() -> Pipeline:
        return Pipeline(
            [("preprocess", _preprocess(features, scale=True)), ("lr", LogisticRegression(C=c, max_iter=2000))]
        )

    return factory


def make_lightgbm(features: list[str]) -> Callable[[], Pipeline]:
    def factory() -> Pipeline:
        return Pipeline(
            [
                ("preprocess", _preprocess(features, scale=False)),
                (
                    "lgbm",
                    LGBMClassifier(
                        n_estimators=200,
                        learning_rate=0.03,
                        num_leaves=7,
                        min_child_samples=8,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.7,
                        reg_lambda=1.0,
                        random_state=42,
                        verbose=-1,
                    ),
                ),
            ]
        )

    return factory


def make_random_forest(features: list[str]) -> Callable[[], Pipeline]:
    def factory() -> Pipeline:
        return Pipeline(
            [
                ("preprocess", _preprocess(features, scale=False)),
                ("rf", RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1)),
            ]
        )

    return factory


def _gold_baseline() -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("lr", LogisticRegression(max_iter=1000))])


# LightGBM needs more games than one player usually has before it can beat a regularized linear model.
MIN_MATCHES_FOR_BOOSTING = 80


def _importance_pairs(model: Pipeline, x: pd.DataFrame, y: pd.Series, features: list[str]) -> list[dict[str, float]]:
    if y.nunique() < 2:
        return []
    try:
        result = permutation_importance(model, x, y, n_repeats=5, random_state=42, scoring="neg_brier_score")
    except Exception:
        return []
    pairs = [
        {"feature": feature, "importance": max(float(score), 0.0)}
        for feature, score in zip(features, result.importances_mean, strict=True)
    ]
    pairs.sort(key=lambda item: item["importance"], reverse=True)
    if not pairs or pairs[0]["importance"] <= 0:
        return []
    return pairs


def fit_models(df: pd.DataFrame) -> TrainedModels:
    """Evaluate candidate models with time-ordered CV, then fit the best one on all games. Pure: writes nothing."""
    df = ensure_feature_columns(df.sort_values("timestamp").reset_index(drop=True))
    if len(df) < MIN_MATCHES_TO_TRAIN:
        raise ValueError("Need at least 20 matches to train a stable model.")
    y = df[TARGET_COL].astype(int)
    if y.nunique() < 2:
        raise ValueError("All analyzed games have the same result, so there's nothing to learn from yet.")

    candidates = {"logistic": make_logistic(FEATURE_COLS)}
    if len(df) >= MIN_MATCHES_FOR_BOOSTING:
        candidates["lightgbm"] = make_lightgbm(FEATURE_COLS)
    evaluations = {
        name: evaluate(df, FEATURE_COLS, factory, gold_baseline_factory=_gold_baseline)
        for name, factory in candidates.items()
    }
    primary_name = min(
        evaluations, key=lambda n: evaluations[n].get("metrics", {}).get("brier", {}).get("value") or 1.0
    )
    evaluation = evaluations[primary_name]

    model = candidates[primary_name]()
    model.fit(df[FEATURE_COLS], y)

    rf_eval = evaluate(df, FEATURE_COLS, make_random_forest(FEATURE_COLS))
    rf_baseline = make_random_forest(FEATURE_COLS)()
    rf_baseline.fit(df[FEATURE_COLS], y)
    early_eval = evaluate(df, EARLY_FEATURE_COLS, make_logistic(EARLY_FEATURE_COLS), gold_baseline_factory=None)
    early_model = make_logistic(EARLY_FEATURE_COLS)()
    early_model.fit(df[EARLY_FEATURE_COLS], y)

    folds = time_series_folds(len(df))
    scored = np.concatenate([test for _, test in folds]) if folds else np.array([], dtype=int)
    agreement = 1.0
    if len(scored):
        p_primary = out_of_fold_predictions(df[FEATURE_COLS], y, candidates[primary_name], folds)[scored]
        p_rf = out_of_fold_predictions(df[FEATURE_COLS], y, make_random_forest(FEATURE_COLS), folds)[scored]
        agreement = float(((p_primary >= 0.5) == (p_rf >= 0.5)).mean())

    importance_pairs = _importance_pairs(model, df[FEATURE_COLS], y, FEATURE_COLS)
    m = evaluation.get("metrics", {})
    metrics = {
        "num_matches": int(len(df)),
        "train_size": int(len(df)),
        "test_size": int(evaluation.get("n_scored", 0)),
        "primary_model": primary_name,
        "accuracy": (m.get("accuracy") or {}).get("value"),
        "roc_auc": (m.get("roc_auc") or {}).get("value"),
        "brier": (m.get("brier") or {}).get("value"),
        "rf_baseline_accuracy": (rf_eval.get("metrics", {}).get("accuracy") or {}).get("value"),
        "rf_baseline_roc_auc": (rf_eval.get("metrics", {}).get("roc_auc") or {}).get("value"),
        "model_agreement": agreement,
        "early_model_accuracy": (early_eval.get("metrics", {}).get("accuracy") or {}).get("value"),
        "early_model_roc_auc": (early_eval.get("metrics", {}).get("roc_auc") or {}).get("value"),
        "feature_importance_method": "permutation" if importance_pairs else "unavailable",
        "feature_importance": importance_pairs[:25],
        "reliability": evaluation.get("reliability", "low"),
        "reliability_reasons": evaluation.get("reasons", []),
        "evaluation": evaluation,
    }
    early_metrics = {
        "num_matches": int(len(df)),
        "test_size": int(early_eval.get("n_scored", 0)),
        "accuracy": metrics["early_model_accuracy"],
        "roc_auc": metrics["early_model_roc_auc"],
        "evaluation": early_eval,
        "feature_space": EARLY_FEATURE_COLS,
    }
    return TrainedModels(
        model=model,
        rf_baseline=rf_baseline,
        early_model=early_model,
        metrics=metrics,
        early_metrics=early_metrics,
    )
