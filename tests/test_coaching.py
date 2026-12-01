"""Tests for the coaching engine, on synthetic games with a known answer."""

import numpy as np
import pandas as pd
import pytest

from lol_stat_tracker import coaching


def games(n: int = 40, seed: int = 0, deaths_early: float = 3.0, trend: float = 0.0) -> pd.DataFrame:
    """A player who dies early a lot; early deaths decide their games."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        d15 = max(0.0, rng.normal(deaths_early + trend * i, 1.0))
        win = int(rng.random() < 1 / (1 + np.exp(1.5 * (d15 - deaths_early))))
        rows.append(
            {
                "match_id": f"NA1_{i}",
                "timestamp": 1_700_000_000_000 + i * 3_600_000,
                "role": "MIDDLE",
                "win": win,
                "deaths_before_15": d15,
                "deaths": d15 + rng.normal(2, 1),
                "cs_per_min": rng.normal(7.5, 0.5),
                "vision_per_min": rng.normal(0.8, 0.1),
            }
        )
    return pd.DataFrame(rows)


def comparison_for(df: pd.DataFrame) -> dict:
    """Rank benchmarks where this player is bad at early deaths and good at CS."""
    return {
        "role": "MIDDLE",
        "tier": "GOLD",
        "exact_tier": True,
        "population_games": 5000,
        "your_games": len(df),
        "stats": [
            {
                "stat": "deaths_before_15",
                "you": float(df["deaths_before_15"].mean()),
                "median": 1.0,
                "p25": 0.5,
                "p75": 2.0,
                "percentile": 90.0,
                "better_than_pct": 10.0,
                "higher_is_better": False,
            },
            {
                "stat": "cs_per_min",
                "you": float(df["cs_per_min"].mean()),
                "median": 6.5,
                "p25": 6.0,
                "p75": 7.0,
                "percentile": 80.0,
                "better_than_pct": 80.0,
                "higher_is_better": True,
            },
            {
                "stat": "vision_per_min",
                "you": float(df["vision_per_min"].mean()),
                "median": 0.8,
                "p25": 0.6,
                "p75": 1.0,
                "percentile": 50.0,
                "better_than_pct": 50.0,
                "higher_is_better": True,
            },
        ],
    }


def test_focus_is_the_weak_controllable_habit() -> None:
    df = games()
    focus = coaching.choose_focus(df, comparison_for(df), drivers={"deaths_before_15": 1.0})
    assert focus["stat"] == "deaths_before_15"
    assert focus["compare"] == "rank"
    # A realistic step toward the target, not the whole gap at once.
    assert focus["target"] == 1.0
    assert focus["you"] - focus["goal"] == pytest.approx(coaching.CONTROLLABLE["deaths_before_15"].step)
    assert focus["headline"].startswith("Get your deaths before 15 minutes down to")
    assert "players at your rank average 1.0" in focus["why"]


def test_focus_without_rank_data_uses_own_wins() -> None:
    df = games()
    focus = coaching.choose_focus(df, None, drivers={})
    assert focus is not None and focus["compare"] == "wins"
    assert focus["stat"] in {"deaths_before_15", "deaths"}


def test_progress_detects_improvement() -> None:
    improving = games(n=30, trend=-0.12)
    result = coaching.progress(improving, "deaths_before_15")
    assert result["trend"] == "improving"
    assert result["recent"] < result["previous"]
    assert len(result["series"]) == 30 and result["series"][0]["value"] is None


def test_strengths_and_weaknesses_text() -> None:
    df = games()
    strengths, weaknesses = coaching.strengths_and_weaknesses(comparison_for(df))
    assert [s["stat"] for s in strengths] == ["cs_per_min"]
    assert [w["stat"] for w in weaknesses] == ["deaths_before_15"]
    assert "Gold mid laners" in strengths[0]["text"] and "80%" in strengths[0]["text"]


def test_personal_adjustment_interval() -> None:
    rng = np.random.default_rng(1)
    p = np.full(200, 0.5)
    lucky = (rng.random(200) < 0.65).astype(int)
    adj = coaching.personal_adjustment(lucky, p)
    assert adj["low"] > 0 and "more games" in adj["text"]
    even = coaching.personal_adjustment((rng.random(30) < 0.5).astype(int), np.full(30, 0.5))
    assert even["low"] < 0 < even["high"] and "about as often" in even["text"]
    assert coaching.personal_adjustment(np.array([1, 0]), np.array([0.5, 0.5])) is None


def test_what_ifs_only_for_habits_below_typical() -> None:
    df = games()

    def predict(frame: pd.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(1.5 * (frame["deaths_before_15"].to_numpy() - 2.0)))

    items = coaching.what_ifs(predict, df, comparison_for(df))
    assert [i["stat"] for i in items] == ["deaths_before_15"]
    assert items[0]["win_rate_delta"] > 0.1
    assert "more wins per 100 games" in items[0]["text"]


def test_linear_explanations_point_the_right_way() -> None:
    from lol_stat_tracker.train import FEATURE_COLS, ensure_feature_columns, make_logistic

    df = games(n=80)
    frame = ensure_feature_columns(df)[FEATURE_COLS]
    model = make_logistic(FEATURE_COLS, c=1.0)()
    model.fit(frame, df["win"])
    names, contrib = coaching.contributions_linear(model, frame, frame)
    explained = coaching.explain_games(names, contrib, df, typical={"deaths_before_15": 1.0})
    worst = int(df["deaths_before_15"].idxmax())
    best = int(df["deaths_before_15"].idxmin())
    assert explained[worst]["hurt"][0]["feature"] == "deaths_before_15"
    assert explained[best]["helped"][0]["feature"] == "deaths_before_15"
    assert explained[worst]["hurt"][0]["typical"] == 1.0


def test_build_payload_shape() -> None:
    df = games()
    payload = coaching.build(df, comparison_for(df), {}, None, [], {"reliability": "low"}, None)
    assert payload["focus"]["progress"]["series"]
    assert payload["performance"]["value"] == round((10 + 80 + 50) / 3)
    assert payload["summary"].startswith(payload["form"]["text"])
    no_rank = coaching.build(df, None, {}, None, [], {"reliability": "low"}, None)
    assert no_rank["performance"]["value"] is None and no_rank["strengths"] == []


def test_population_model_explanations_and_trust(monkeypatch) -> None:
    from test_ml import _population_frame

    from lol_stat_tracker.ml import population
    from lol_stat_tracker.web import coaching_report

    monkeypatch.setattr(population, "MIN_ROLE_ROWS", 200)
    frame = _population_frame(400)
    models, metrics = population.fit_role_models(frame)
    role_models = {"MIDDLE": (models["MIDDLE"], metrics["roles"]["MIDDLE"])}

    player = frame[frame["role"] == "MIDDLE"].head(30).reset_index(drop=True)
    player["match_id"] = [f"P_{i}" for i in range(len(player))]
    explained = coaching_report.explanations(player, role_models, None, None)
    assert set(explained) == set(player["match_id"])
    assert all(e["source"] == "population" for e in explained.values())
    worst = player.loc[player["gold_diff_15"].idxmin(), "match_id"]
    assert explained[worst]["hurt"][0]["feature"] in {"gold_diff_15", "deaths"}


def test_explanations_never_credit_a_worse_than_typical_stat() -> None:
    rows = pd.DataFrame({"assists": [3.0, 12.0], "deaths": [9.0, 2.0], "aggression_index": [1.0, 1.0]})
    names = ["num__assists", "num__deaths", "num__aggression_index"]
    # The model credits low assists in game 0 (an interaction); that must not show as "helped".
    contrib = np.array([[0.5, -0.4, 0.9], [0.3, 0.2, -0.9]])
    out = coaching.explain_games(names, contrib, rows, typical={"assists": 8.0, "deaths": 5.0, "aggression_index": 0.0})
    assert out[0]["helped"] == [] and [f["feature"] for f in out[0]["hurt"]] == ["deaths"]
    assert [f["feature"] for f in out[1]["helped"]] == ["assists", "deaths"]
    assert out[1]["helped"][0]["label"] == "Assists" and out[1]["hurt"] == []


def test_rank_focus_uses_only_the_benchmark_role() -> None:
    mid = games(n=30)
    # Many off-role games with very few early deaths would hide the mid-lane problem if mixed in.
    top = games(n=30, seed=3, deaths_early=0.2).assign(role="TOP", match_id=lambda d: "T" + d["match_id"])
    top["timestamp"] = top["timestamp"] + 10_000_000_000
    payload = coaching.build(pd.concat([mid, top]), comparison_for(mid), {}, None, [], {"reliability": "low"}, None)
    assert payload["focus"]["stat"] == "deaths_before_15"
    assert payload["focus"]["you"] > 2.0
    assert len(payload["focus"]["progress"]["series"]) == 30
