"""Population models: what wins games for each role, and how a player compares with others at their rank.

Trained on every participant of every cached game (ten rows per game), which quickly reaches tens of thousands of
rows, instead of one player's few dozen games.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from lol_stat_tracker.ml.evaluation import (
    bootstrap_metrics,
    calibration_bins,
    expected_calibration_error,
    heldout_permutation_importance,
)
from lol_stat_tracker.train import CATEGORICAL_COLS, FEATURE_COLS

MODEL_NAME = "population_win"
BENCHMARK_NAME = "population_benchmarks"
# Bump when POPULATION_FEATURES or the benchmark format changes incompatibly. ("means" was added later; older
# benchmarks without it still load, and death patterns then compare with the player's own wins.)
POPULATION_VERSION = 1

ROLES = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")
# A role model needs this many player-games; a rank benchmark bucket needs MIN_BENCHMARK_ROWS.
MIN_ROLE_ROWS = 500
MIN_BENCHMARK_ROWS = 60

# Champion identity is left out on purpose: coaching should be about what the player does, not what they pick.
POPULATION_FEATURES = [c for c in FEATURE_COLS if c not in {"champion", "role"}]

# Stats shown as "you vs. players at your rank". Direction: +1 means higher is better.
BENCHMARK_STATS: dict[str, int] = {
    "cs_per_min": 1,
    "cs_10": 1,
    "gold_diff_10": 1,
    "xp_diff_10": 1,
    "deaths": -1,
    "deaths_before_15": -1,
    "kill_participation": 1,
    "damage_per_min": 1,
    "vision_per_min": 1,
    "control_wards_per_game": 1,
    "dragon_participation_rate": 1,
    "turret_participation_rate": 1,
}
# Benchmarked for the playstyle wheel's Aggression axis only, so coaching and the performance score don't change.
# Benchmarks trained before these were added simply lack them, and the wheel leaves that axis empty.
WHEEL_ONLY_STATS: dict[str, int] = {"solo_kills": 1, "kill_share": 1}
# How a player dies (see timeline.death_patterns). Most games have none of each, so these are compared as averages
# per game instead of percentiles. "deaths" is here for the share of deaths each pattern explains.
DEATH_PATTERN_STATS = (
    "deaths",
    "deaths_caught_alone",
    "deaths_solo_lost",
    "deaths_enemy_side",
    "deaths_before_enemy_objective",
    "deaths_while_ahead",
    "shutdowns_given",
)
QUANTILES = np.linspace(0, 1, 101)


def make_role_model() -> Pipeline:
    categorical = [c for c in POPULATION_FEATURES if c in CATEGORICAL_COLS]
    numeric = [c for c in POPULATION_FEATURES if c not in CATEGORICAL_COLS]
    preprocess = ColumnTransformer(
        [
            ("num", "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocess),
            (
                "lgbm",
                LGBMClassifier(
                    n_estimators=400,
                    learning_rate=0.04,
                    num_leaves=31,
                    min_child_samples=40,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.7,
                    reg_lambda=2.0,
                    random_state=42,
                    verbose=-1,
                ),
            ),
        ]
    )


def _gold_baseline() -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("lr", LogisticRegression(max_iter=1000))])


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for col in POPULATION_FEATURES:
        if col not in frame.columns:
            frame[col] = "UNKNOWN" if col in CATEGORICAL_COLS else np.nan
    for col in POPULATION_FEATURES:
        if col in CATEGORICAL_COLS:
            frame[col] = frame[col].fillna("UNKNOWN").astype(str)
        else:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["win"] = frame["win"].astype(int)
    return frame


def fit_role_models(frame: pd.DataFrame, n_splits: int = 5) -> tuple[dict[str, Pipeline], dict[str, Any]]:
    """One model per role with enough rows, each cross-validated grouped by game against a gold-only baseline."""
    frame = prepare(frame)
    models: dict[str, Pipeline] = {}
    metrics: dict[str, Any] = {"version": POPULATION_VERSION, "roles": {}}
    for role in ROLES:
        part = frame[frame["role"] == role].reset_index(drop=True)
        if len(part) < MIN_ROLE_ROWS or part["win"].nunique() < 2:
            metrics["roles"][role] = {"rows": int(len(part)), "trained": False}
            continue
        x, y, groups = part[POPULATION_FEATURES], part["win"].to_numpy(), part["match_id"]
        p_model = np.zeros(len(part))
        p_base = np.zeros(len(part))
        gold = part[["gold_diff_15"]].astype(float)
        folds = list(GroupKFold(n_splits=n_splits).split(x, y, groups))
        for train_idx, test_idx in folds:
            p_model[test_idx] = (
                make_role_model().fit(x.iloc[train_idx], y[train_idx]).predict_proba(x.iloc[test_idx])[:, 1]
            )
            p_base[test_idx] = (
                _gold_baseline().fit(gold.iloc[train_idx], y[train_idx]).predict_proba(gold.iloc[test_idx])[:, 1]
            )
        scored = bootstrap_metrics(y, p_model, n_boot=200)
        base = bootstrap_metrics(y, p_base, n_boot=200)
        model = make_role_model().fit(x, y)
        models[role] = model
        metrics["roles"][role] = {
            "rows": int(len(part)),
            "games": int(part["match_id"].nunique()),
            "trained": True,
            "metrics": {k: v.as_dict() for k, v in scored.items()},
            "baseline": {k: v.as_dict() for k, v in base.items()},
            "beats_baseline": bool(scored["brier"].value < base["brier"].value),
            "calibration": calibration_bins(y, p_model, n_bins=10),
            "calibration_error": expected_calibration_error(y, p_model, n_bins=10),
            # Held-out importance on a subsample of folds/rows keeps this affordable on large populations.
            "drivers": heldout_permutation_importance(
                make_role_model, x, y, POPULATION_FEATURES, _subsample(folds, 3000), n_repeats=2
            )[:15],
        }
    return models, metrics


def _subsample(folds: list[tuple[np.ndarray, np.ndarray]], max_test_rows: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Use two folds, with at most max_test_rows unseen rows between them."""
    rng = np.random.default_rng(0)
    picked = folds[:2]
    per_fold = max_test_rows // max(len(picked), 1)
    return [
        (train, test if len(test) <= per_fold else np.sort(rng.choice(test, per_fold, replace=False)))
        for train, test in picked
    ]


def build_benchmarks(frame: pd.DataFrame) -> dict[str, Any]:
    """Quantiles of each benchmark stat per role and tier (and per role across all ranks as a fallback)."""
    out: dict[str, Any] = {"version": POPULATION_VERSION, "buckets": {}}
    frame = frame.copy()
    for role in ROLES:
        role_rows = frame[frame["role"] == role]
        buckets = [("ALL", role_rows)] + [
            (str(tier), rows) for tier, rows in role_rows.groupby("tier", dropna=True) if str(tier) != "None"
        ]
        for tier, rows in buckets:
            if len(rows) < MIN_BENCHMARK_ROWS:
                continue
            stats = {}
            for stat in {**BENCHMARK_STATS, **WHEEL_ONLY_STATS}:
                if stat not in rows.columns:
                    continue
                values = pd.to_numeric(rows[stat], errors="coerce").dropna().to_numpy()
                if len(values) >= MIN_BENCHMARK_ROWS:
                    stats[stat] = [float(q) for q in np.quantile(values, QUANTILES)]
            means = {}
            for stat in DEATH_PATTERN_STATS:
                if stat in rows.columns:
                    values = pd.to_numeric(rows[stat], errors="coerce").dropna()
                    if len(values) >= MIN_BENCHMARK_ROWS:
                        means[stat] = float(values.mean())
            out["buckets"][f"{role}:{tier}"] = {"rows": int(len(rows)), "quantiles": stats, "means": means}
    return out


def percentile(quantiles: list[float], value: float) -> float:
    """Share (0-100) of the population's games below `value`, interpolated between stored quantiles."""
    q = np.asarray(quantiles)
    # Ties (many identical values, e.g. 0 deaths) get the middle of the tied range.
    lo = int(np.searchsorted(q, value, side="left"))
    hi = int(np.searchsorted(q, value, side="right"))
    if hi > lo:
        return float(QUANTILES[lo:hi].mean() * 100)
    if value < q[0]:
        return 0.0
    if value > q[-1]:
        return 100.0
    return float(np.interp(value, q, QUANTILES * 100))


def informative(quantiles: list[float]) -> bool:
    """False when nearly every game has the same value, so a percentile would mean nothing."""
    return quantiles[90] > quantiles[10]


def compare_player(
    benchmarks: dict[str, Any],
    player_games: pd.DataFrame,
    role: str,
    tier: str | None,
    stats: dict[str, int] | None = None,
) -> dict[str, Any] | None:
    """The player's averages in their main role against the closest benchmark bucket."""
    buckets = benchmarks.get("buckets", {})
    key = f"{role}:{tier}" if tier and f"{role}:{tier}" in buckets else f"{role}:ALL"
    bucket = buckets.get(key)
    games = player_games[player_games["role"] == role] if "role" in player_games else player_games
    if bucket is None or games.empty:
        return None
    rows = []
    for stat, direction in (stats or BENCHMARK_STATS).items():
        quantiles = bucket["quantiles"].get(stat)
        if quantiles is None or stat not in games or not informative(quantiles):
            continue
        values = pd.to_numeric(games[stat], errors="coerce").dropna()
        if values.empty:
            continue
        mean = float(values.mean())
        pct = percentile(quantiles, mean)
        rows.append(
            {
                "stat": stat,
                "you": mean,
                "median": quantiles[50],
                "p25": quantiles[25],
                "p75": quantiles[75],
                "percentile": pct,
                # "Better than X% of games", whichever direction is good for this stat.
                "better_than_pct": pct if direction > 0 else 100 - pct,
                "higher_is_better": direction > 0,
            }
        )
    return {
        "role": role,
        "tier": key.split(":")[1],
        "exact_tier": key.split(":")[1] == tier,
        "population_games": bucket["rows"],
        "your_games": int(len(games)),
        "stats": rows,
        # Typical deaths of each kind per game at this rank, for "how your deaths happen".
        "death_means": dict(bucket.get("means") or {}),
    }
