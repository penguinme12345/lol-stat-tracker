"""End-to-end smoke test: train on a synthetic dataset and build every report.

Catches breakage from dependency upgrades (pandas, scikit-learn, LightGBM) across the whole ML path.
"""

import numpy as np
import pandas as pd
import pytest

import lol_stat_tracker.insights as insights
import lol_stat_tracker.train as train
from lol_stat_tracker.api import IntelligenceResponse

CATEGORICAL = {"champion", "role", "diff_reference", "opponent_resolution_quality"}


@pytest.fixture()
def synthetic_workspace(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    n = 60
    data: dict[str, object] = {
        "match_id": [f"NA1_{i}" for i in range(n)],
        "timestamp": 1_700_000_000_000 + np.arange(n) * 86_400_000,
        "queue_id": 420,
    }
    for col in set(train.FEATURE_COLS + train.EARLY_FEATURE_COLS):
        if col in CATEGORICAL:
            continue
        data[col] = rng.normal(5, 2, n).round(3)
    data["champion"] = rng.choice(["Ahri", "Zed", "Akali"], n)
    data["role"] = "MIDDLE"
    data["diff_reference"] = "role_match"
    data["opponent_resolution_quality"] = "high"
    data["deaths"] = rng.integers(0, 10, n)
    data["kills"] = rng.integers(0, 12, n)
    data["assists"] = rng.integers(0, 15, n)
    data["ahead_at_10"] = rng.integers(0, 2, n)
    data["ahead_at_15"] = rng.integers(0, 2, n)
    data["behind_at_15"] = 1 - data["ahead_at_15"]  # type: ignore[operator]
    data["gold_diff_10"] = rng.normal(0, 600, n).round(1)
    data["win"] = (data["gold_diff_10"] + rng.normal(0, 400, n) > 0).astype(int)  # type: ignore[operator]

    csv_path = tmp_path / "matches.csv"
    pd.DataFrame(data).to_csv(csv_path, index=False)

    paths = {
        "MATCHES_CSV_PATH": csv_path,
        "MODEL_PATH": tmp_path / "primary.pkl",
        "RF_BASELINE_MODEL_PATH": tmp_path / "rf.pkl",
        "EARLY_MODEL_PATH": tmp_path / "early.pkl",
        "METRICS_PATH": tmp_path / "metrics.json",
        "EARLY_METRICS_PATH": tmp_path / "early_metrics.json",
        "LAST_GAME_REPORT_PATH": tmp_path / "last.md",
        "WEEKLY_REPORT_PATH": tmp_path / "weekly.md",
    }
    for module in (train, insights):
        for name, value in paths.items():
            if hasattr(module, name):
                monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(train, "ensure_directories", lambda: None)
    monkeypatch.setattr(insights, "ensure_directories", lambda: None)
    return tmp_path


def test_train_and_reports_end_to_end(synthetic_workspace) -> None:
    train.train_win_model()
    assert (synthetic_workspace / "primary.pkl").exists()

    report = insights.intelligence_report_payload()
    IntelligenceResponse(**report)  # matches the API contract
    assert 0 <= report["performance_index"] <= 100

    assert isinstance(insights.intelligence_deep_report_payload(), dict)
    assert insights.last_game_payload()
    assert insights.weekly_summary_payload()
    insights.build_last_game_report()
    insights.build_weekly_summary()
