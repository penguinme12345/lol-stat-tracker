"""Honest model evaluation: time-ordered cross-validation, bootstrap intervals, calibration and baselines.

One player has tens of games, not thousands, so a single 80/20 split gives a test set of four or five games and
numbers that are mostly noise. Everything here pools out-of-fold predictions across several time-ordered folds and
reports an interval with each metric, so callers can tell a real signal from luck.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

# A model must beat both of these on out-of-fold Brier score to be trusted.
BASELINE_MAJORITY = "majority"
BASELINE_GOLD15 = "gold_diff_15"

ModelFactory = Callable[[], Any]


@dataclass(frozen=True)
class Interval:
    value: float | None
    low: float | None
    high: float | None

    def as_dict(self) -> dict[str, float | None]:
        return {"value": self.value, "low": self.low, "high": self.high}


def time_series_folds(n: int, n_splits: int = 5, min_train: int = 12) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds over rows sorted oldest first: train on everything before each test block."""
    if n <= min_train:
        return []
    n_splits = max(1, min(n_splits, n - min_train))
    edges = np.linspace(min_train, n, n_splits + 1).round().astype(int)
    folds = []
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        if stop > start:
            folds.append((np.arange(0, start), np.arange(start, stop)))
    return folds


def out_of_fold_predictions(
    x: pd.DataFrame,
    y: pd.Series,
    make_model: ModelFactory,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Probability of y=1 for every row that lands in a test fold (NaN elsewhere)."""
    proba = np.full(len(y), np.nan)
    y_arr = np.asarray(y)
    for train_idx, test_idx in folds:
        y_train = y_arr[train_idx]
        if len(np.unique(y_train)) < 2:
            # Every training game had the same result: the honest prediction is that rate.
            proba[test_idx] = float(y_train.mean())
            continue
        model = make_model()
        model.fit(x.iloc[train_idx], y_train)
        proba[test_idx] = model.predict_proba(x.iloc[test_idx])[:, 1]
    return proba


def heldout_permutation_importance(
    make_model: ModelFactory,
    x: pd.DataFrame,
    y: pd.Series | np.ndarray,
    features: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    n_repeats: int = 3,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Permutation importance (rise in Brier score) measured on each fold's unseen rows, averaged by fold size.

    Measuring it on the rows a model was fit on would reward features it merely memorized. All shuffled copies of a
    fold are scored in one predict call, which is what keeps this fast.
    """
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y)
    totals = np.zeros(len(features))
    weight = 0
    for train_idx, test_idx in folds:
        if len(np.unique(y_arr[train_idx])) < 2:
            continue
        model = make_model()
        model.fit(x.iloc[train_idx], y_arr[train_idx])
        test = x.iloc[test_idx].reset_index(drop=True)
        y_test = y_arr[test_idx]
        base = brier(y_test, model.predict_proba(test)[:, 1])
        copies = []
        for feature in features:
            for _ in range(n_repeats):
                shuffled = test.copy()
                shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
                copies.append(shuffled)
        p = model.predict_proba(pd.concat(copies, ignore_index=True))[:, 1].reshape(len(features), n_repeats, len(test))
        drops = ((p - y_test) ** 2).mean(axis=2).mean(axis=1) - base
        totals += drops * len(test_idx)
        weight += len(test_idx)
    if weight == 0:
        return []
    pairs = [{"feature": f, "importance": float(v)} for f, v in zip(features, totals / weight, strict=True) if v > 0]
    pairs.sort(key=lambda item: item["importance"], reverse=True)
    return pairs


def majority_baseline(y: pd.Series, folds: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Predict each fold's training win rate for every test game."""
    proba = np.full(len(y), np.nan)
    y_arr = np.asarray(y, dtype=float)
    for train_idx, test_idx in folds:
        proba[test_idx] = y_arr[train_idx].mean()
    return proba


def fast_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    """ROC AUC via the rank-sum identity; same result as sklearn's, without its per-call validation overhead."""
    y = np.asarray(y)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(p)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - y) ** 2))


def _metric_values(y: np.ndarray, p: np.ndarray) -> dict[str, float | None]:
    # Bootstrap calls this hundreds of times, so it sticks to plain numpy.
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "roc_auc": fast_auc(y, p),
        "accuracy": float(((p >= 0.5).astype(int) == y).mean()),
        "brier": brier(y, p),
        "log_loss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
    }


def bootstrap_metrics(
    y: np.ndarray, p: np.ndarray, n_boot: int = 300, level: float = 0.9, seed: int = 7
) -> dict[str, Interval]:
    """Point estimates plus percentile bootstrap intervals for AUC, accuracy, Brier and log loss."""
    point = _metric_values(y, p)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        values = _metric_values(y[idx], p[idx])
        for key, value in values.items():
            if value is not None:
                samples[key].append(value)
    tail = (1 - level) / 2 * 100
    out = {}
    for key, value in point.items():
        s = samples[key]
        if value is None or len(s) < n_boot // 2:
            out[key] = Interval(value, None, None)
        else:
            out[key] = Interval(value, float(np.percentile(s, tail)), float(np.percentile(s, 100 - tail)))
    return out


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 5) -> list[dict[str, float | int]]:
    """Reliability table: in each predicted-probability bin, how often the player actually won."""
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        mask = (p >= low) & ((p < high) if high < 1 else (p <= high))
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "low": float(low),
                "high": float(high),
                "predicted": float(p[mask].mean()),
                "actual": float(y[mask].mean()),
                "count": int(mask.sum()),
            }
        )
    return rows


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 5) -> float:
    bins = calibration_bins(y, p, n_bins)
    total = sum(b["count"] for b in bins) or 1
    return float(sum(b["count"] * abs(b["predicted"] - b["actual"]) for b in bins) / total)


def reliability_verdict(
    model: dict[str, Interval], baselines: dict[str, dict[str, Interval]], n_scored: int
) -> tuple[str, list[str]]:
    """'high' / 'moderate' / 'low', plus plain-language reasons. Low means: don't show model-driven claims."""
    reasons: list[str] = []
    auc = model["roc_auc"]
    brier = model["brier"].value
    best_baseline = min((b["brier"].value for b in baselines.values() if b["brier"].value is not None), default=None)

    if n_scored < 15:
        reasons.append(f"Only {n_scored} games could be used to test the model.")
        return "low", reasons
    if brier is None or best_baseline is None or brier >= best_baseline:
        reasons.append("The model doesn't predict your results better than a simple baseline yet.")
        return "low", reasons
    if auc.low is None or auc.low <= 0.5:
        reasons.append("The model's edge over a coin flip is within the margin of error.")
        return "low", reasons
    if auc.low >= 0.65 and n_scored >= 60:
        return "high", reasons
    reasons.append("The model finds a real pattern, but more games will sharpen it.")
    return "moderate", reasons


def evaluate(
    df: pd.DataFrame,
    features: list[str],
    make_model: ModelFactory,
    target: str = "win",
    n_splits: int = 5,
    min_train: int = 12,
    gold_baseline_factory: ModelFactory | None = None,
) -> dict[str, Any]:
    """Time-ordered CV of `make_model` on `df` (sorted oldest first) against the two baselines."""
    y = df[target].astype(int).reset_index(drop=True)
    x = df[features].reset_index(drop=True)
    folds = time_series_folds(len(df), n_splits=n_splits, min_train=min_train)
    if not folds:
        return {"n_games": int(len(df)), "n_scored": 0, "reliability": "low", "reasons": ["Not enough games."]}

    scored = np.concatenate([test for _, test in folds])
    y_scored = y.to_numpy()[scored]
    p_model = out_of_fold_predictions(x, y, make_model, folds)[scored]
    model_metrics = bootstrap_metrics(y_scored, p_model)

    baselines: dict[str, dict[str, Interval]] = {
        BASELINE_MAJORITY: bootstrap_metrics(y_scored, majority_baseline(y, folds)[scored]),
    }
    if gold_baseline_factory is not None and "gold_diff_15" in df.columns:
        gold_x = df[["gold_diff_15"]].reset_index(drop=True).astype(float)
        p_gold = out_of_fold_predictions(gold_x, y, gold_baseline_factory, folds)[scored]
        baselines[BASELINE_GOLD15] = bootstrap_metrics(y_scored, p_gold)

    verdict, reasons = reliability_verdict(model_metrics, baselines, len(scored))
    return {
        # Held-out probabilities for the scored games, for callers that compare models; not JSON-serializable.
        "oof_predictions": p_model,
        "method": f"time-ordered cross-validation, {len(folds)} folds",
        "n_games": int(len(df)),
        "n_scored": int(len(scored)),
        "metrics": {k: v.as_dict() for k, v in model_metrics.items()},
        "baselines": {name: {k: v.as_dict() for k, v in m.items()} for name, m in baselines.items()},
        "calibration": calibration_bins(y_scored, p_model),
        "calibration_error": expected_calibration_error(y_scored, p_model),
        "reliability": verdict,
        "reasons": reasons,
    }
