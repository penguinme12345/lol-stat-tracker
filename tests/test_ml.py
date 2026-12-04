"""Tests for model evaluation and the timeline win-probability model, on synthetic data with a known answer."""

import math
import random
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from lol_stat_tracker.ml import evaluation, winprob


def synthetic_game(seed: int, minutes: int = 30) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """A game where blue's gold lead drifts randomly and the final lead decides (noisily) who wins."""
    rng = random.Random(seed)
    drift = rng.gauss(0, 120)
    lead = 0.0
    frames = []
    kills = []
    for minute in range(minutes + 1):
        lead += drift + rng.gauss(0, 250)
        participant_frames = {}
        for pid in range(1, 11):
            share = lead / 10 if pid <= 5 else -lead / 10
            participant_frames[str(pid)] = {"totalGold": int(500 + 400 * minute + share), "xp": 450 * minute}
        events = []
        if minute and rng.random() < 0.5:
            blue_kill = rng.random() < 1 / (1 + math.exp(-lead / 1500))
            killer, victim = (rng.randint(1, 5), rng.randint(6, 10)) if blue_kill else (rng.randint(6, 10), 3)
            events.append(
                {"type": "CHAMPION_KILL", "timestamp": minute * 60_000 - 20_000, "killerId": killer, "victimId": victim}
            )
            kills.append(blue_kill)
        frames.append({"timestamp": minute * 60_000, "participantFrames": participant_frames, "events": events})
    blue_wins = rng.random() < 1 / (1 + math.exp(-lead / 2500))
    participants = [
        {"participantId": pid, "teamId": 100 if pid <= 5 else 200, "win": (pid <= 5) == blue_wins}
        for pid in range(1, 11)
    ]
    payload = {
        "info": {
            "participants": participants,
            "teams": [{"teamId": 100, "win": blue_wins}, {"teamId": 200, "win": not blue_wins}],
        }
    }
    return f"G_{seed}", payload, {"info": {"frames": frames}}


@pytest.fixture(scope="module")
def trained():
    frame = winprob.training_rows(synthetic_game(seed) for seed in range(300))
    model, metrics = winprob.evaluate_and_fit(frame)
    return frame, model, metrics


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def test_time_series_folds_never_train_on_the_future() -> None:
    folds = evaluation.time_series_folds(40, n_splits=4, min_train=12)
    assert len(folds) == 4
    covered = np.concatenate([test for _, test in folds])
    assert covered.tolist() == list(range(12, 40))
    for train, test in folds:
        assert train.max() < test.min()


def _frame(n: int, signal: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-signal * x))
    return pd.DataFrame({"x": x, "noise": rng.normal(size=n), "win": (rng.random(n) < p).astype(int)})


def _logistic():
    return LogisticRegression(C=0.5)


def test_random_labels_are_judged_unreliable() -> None:
    result = evaluation.evaluate(_frame(60, signal=0.0), ["noise"], _logistic)
    assert result["reliability"] == "low"
    assert result["reasons"]
    auc = result["metrics"]["roc_auc"]
    assert auc["low"] < 0.5 < auc["high"] or auc["low"] <= 0.5


def test_strong_signal_is_trusted_and_beats_baseline() -> None:
    result = evaluation.evaluate(_frame(200, signal=3.0), ["x"], _logistic)
    assert result["reliability"] == "high"
    assert result["metrics"]["brier"]["value"] < result["baselines"]["majority"]["brier"]["value"]
    assert result["metrics"]["roc_auc"]["low"] > 0.65
    assert result["n_scored"] == 200 - 12


def test_too_few_games_reports_low() -> None:
    result = evaluation.evaluate(_frame(10, signal=3.0), ["x"], _logistic)
    assert result["reliability"] == "low"
    assert result["n_scored"] == 0


def test_calibration_bins_cover_all_predictions() -> None:
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.1, 0.3, 0.6, 0.9, 1.0])
    bins = evaluation.calibration_bins(y, p, n_bins=5)
    assert sum(b["count"] for b in bins) == 5
    assert evaluation.expected_calibration_error(y, p, n_bins=5) < 0.3


# ---------------------------------------------------------------------------
# Win probability
# ---------------------------------------------------------------------------


def test_training_rows_are_mirrored(trained) -> None:
    frame, *_ = trained
    blue = frame[frame["side"] == 100].reset_index(drop=True)
    red = frame[frame["side"] == 200].reset_index(drop=True)
    assert (blue["win"] + red["win"] == 1).all()
    assert np.allclose(blue["gold_diff_k"], -red["gold_diff_k"])
    assert np.allclose(blue["minute"], red["minute"])


def test_model_learns_and_is_calibrated(trained) -> None:
    _, _, metrics = trained
    assert metrics["games"] == 300
    assert metrics["metrics"]["roc_auc"]["value"] > 0.75
    assert metrics["calibration_error"] < 0.08
    assert metrics["metrics"]["brier"]["value"] <= metrics["baseline"]["brier"]["value"] + 1e-9


def test_predictions_are_symmetric_and_monotonic(trained) -> None:
    _, model, _ = trained
    base = dict.fromkeys(winprob.STATE_COLUMNS, 0.0) | {"minute": 20.0}
    even = model.predict([base])[0]
    assert even == pytest.approx(0.5, abs=1e-9)

    ahead = base | {"gold_diff_k": 4.0}
    p_ahead, p_behind = model.predict([ahead, winprob.mirror(ahead)])
    assert p_ahead + p_behind == pytest.approx(1.0)
    assert p_ahead > 0.6

    leads = [base | {"gold_diff_k": g} for g in (-6, -3, 0, 3, 6)]
    probs = model.predict(leads)
    assert all(a <= b + 1e-9 for a, b in zip(probs, probs[1:], strict=False))


def test_game_curve_and_key_moments(trained) -> None:
    _, model, _ = trained
    match_id, payload, timeline = synthetic_game(1234)
    participants = payload["info"]["participants"]
    curve = winprob.game_curve(model, timeline, participants, team_id=100, participant_id=3)
    assert len(curve["series"]) == 31
    assert all(0 <= point["win_prob"] <= 1 for point in curve["series"])
    deaths = [m for m in curve["moments"] if m["text"] == "You died"]
    assert all(m["impact"] <= 0 for m in deaths)
    red = winprob.game_curve(model, timeline, participants, team_id=200, participant_id=8)
    for a, b in zip(curve["series"], red["series"], strict=True):
        assert a["win_prob"] + b["win_prob"] == pytest.approx(1.0, abs=1e-6)


def test_events_are_credited_to_the_right_team() -> None:
    team_of = {pid: 100 if pid <= 5 else 200 for pid in range(1, 11)}
    timeline = {
        "info": {
            "frames": [
                {
                    "timestamp": 0,
                    "events": [
                        {"type": "BUILDING_KILL", "timestamp": 1, "buildingType": "TOWER_BUILDING", "teamId": 200},
                        {
                            "type": "ELITE_MONSTER_KILL",
                            "timestamp": 2,
                            "monsterType": "BARON_NASHOR",
                            "killerTeamId": 200,
                        },
                        {
                            "type": "ELITE_MONSTER_KILL",
                            "timestamp": 3,
                            "monsterType": "DRAGON",
                            "monsterSubType": "ELDER_DRAGON",
                            "killerTeamId": 100,
                        },
                        {"type": "CHAMPION_KILL", "timestamp": 4, "killerId": 0, "victimId": 7},
                    ],
                }
            ]
        }
    }
    events = winprob.team_events(timeline, team_of)
    assert [(e.column, e.team) for e in events] == [
        ("tower_diff", 100),
        ("baron_diff", 200),
        ("elder_diff", 100),
        ("kill_diff", 100),
    ]


# ---------------------------------------------------------------------------
# Population
# ---------------------------------------------------------------------------


def _population_frame(n_games: int = 400, seed: int = 0) -> pd.DataFrame:
    """Ten rows per game; deaths and gold lead at 15 drive the result."""
    from lol_stat_tracker.ml.population import ROLES

    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        tier = "GOLD" if g % 2 else "SILVER"
        lead = rng.normal(0, 1500)
        blue_wins = rng.random() < 1 / (1 + np.exp(-lead / 800))
        for side in (1, -1):
            for role in ROLES:
                deaths = max(0, int(rng.normal(5 - side * lead / 1500, 2)))
                rows.append(
                    {
                        "match_id": f"G{g}",
                        "role": role,
                        "tier": tier,
                        "win": int(blue_wins if side == 1 else not blue_wins),
                        "gold_diff_15": side * lead / 5 + rng.normal(0, 200),
                        "deaths": deaths,
                        "cs_per_min": rng.normal(7 if tier == "GOLD" else 6, 1),
                    }
                )
    return pd.DataFrame(rows)


def test_role_models_learn_from_population(monkeypatch) -> None:
    from lol_stat_tracker.ml import population

    monkeypatch.setattr(population, "MIN_ROLE_ROWS", 200)
    models, metrics = population.fit_role_models(_population_frame())
    assert set(models) == set(population.ROLES)
    mid = metrics["roles"]["MIDDLE"]
    assert mid["rows"] == 800 and mid["games"] == 400
    assert mid["metrics"]["roc_auc"]["value"] > 0.7
    drivers = [d["feature"] for d in mid["drivers"]]
    assert drivers and drivers[0] in {"gold_diff_15", "deaths"}


def test_benchmarks_and_percentiles() -> None:
    from lol_stat_tracker.ml import population

    frame = _population_frame(200)
    bench = population.build_benchmarks(frame)
    assert {"MIDDLE:ALL", "MIDDLE:GOLD", "MIDDLE:SILVER"} <= set(bench["buckets"])
    q = bench["buckets"]["MIDDLE:GOLD"]["quantiles"]["cs_per_min"]
    assert population.percentile(q, q[50]) == pytest.approx(50, abs=1)
    assert population.percentile(q, -100) == 0 and population.percentile(q, 100) == 100

    player = pd.DataFrame({"role": ["MIDDLE"] * 5, "cs_per_min": [8.0] * 5, "deaths": [2] * 5})
    gold = population.compare_player(bench, player, "MIDDLE", "GOLD")
    assert gold["tier"] == "GOLD" and gold["exact_tier"]
    stats = {s["stat"]: s for s in gold["stats"]}
    assert stats["cs_per_min"]["percentile"] > 75
    assert stats["deaths"]["better_than_pct"] > 50
    # An unknown tier falls back to every rank for that role.
    fallback = population.compare_player(bench, player, "MIDDLE", "CHALLENGER")
    assert fallback["tier"] == "ALL" and not fallback["exact_tier"]
    # Against Silver, the same CS ranks higher than against Gold.
    silver = {s["stat"]: s for s in population.compare_player(bench, player, "MIDDLE", "SILVER")["stats"]}
    assert silver["cs_per_min"]["percentile"] >= stats["cs_per_min"]["percentile"]


def test_solo_rank_parsing() -> None:
    from lol_stat_tracker.riot_client import solo_rank

    assert solo_rank([]) is None
    assert solo_rank([{"queueType": "RANKED_SOLO_5x5", "tier": "MASTER", "rank": "I", "leaguePoints": 120}]) == {
        "tier": "MASTER",
        "division": None,
        "lp": 120,
        "wins": 0,
        "losses": 0,
    }


def test_percentile_handles_ties_and_flat_stats() -> None:
    from lol_stat_tracker.ml import population

    flat = [0.0] * 101
    assert population.percentile(flat, 0.0) == pytest.approx(50)
    assert not population.informative(flat)
    mostly_zero = [0.0] * 60 + list(np.linspace(0.1, 4, 41))
    assert population.percentile(mostly_zero, 0.0) == pytest.approx(29.5)


def test_fast_metrics_match_sklearn() -> None:
    from sklearn.metrics import brier_score_loss, roc_auc_score

    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 200)
    p = np.round(rng.random(200), 2)  # rounding creates ties
    assert evaluation.fast_auc(y, p) == pytest.approx(roc_auc_score(y, p))
    assert evaluation.brier(y, p) == pytest.approx(brier_score_loss(y, p))
    assert evaluation.fast_auc(np.ones(5), p[:5]) is None


def test_heldout_importance_finds_the_signal() -> None:
    frame = _frame(150, signal=3.0)
    folds = evaluation.time_series_folds(len(frame))
    pairs = evaluation.heldout_permutation_importance(
        _logistic, frame[["x", "noise"]], frame["win"], ["x", "noise"], folds
    )
    assert pairs[0]["feature"] == "x"


def _hand_timeline() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Player 3 (team 100) is caught by two enemies alone; 20 seconds later the enemy takes Baron."""
    participants = [{"participantId": i, "teamId": 100 if i <= 5 else 200} for i in range(1, 11)]
    frames = []
    for minute in range(31):
        pf = {str(i): {"totalGold": 500 + 400 * minute, "xp": 500 * minute} for i in range(1, 11)}
        frames.append({"timestamp": minute * 60_000, "participantFrames": pf, "events": []})
    pick = {
        "type": "CHAMPION_KILL",
        "timestamp": 25 * 60_000,
        "killerId": 7,
        "victimId": 3,
        "assistingParticipantIds": [8],
    }
    baron = {
        "type": "ELITE_MONSTER_KILL",
        "timestamp": 25 * 60_000 + 20_000,
        "monsterType": "BARON_NASHOR",
        "killerTeamId": 200,
    }
    late_kill = {"type": "CHAMPION_KILL", "timestamp": 28 * 60_000, "killerId": 1, "victimId": 9}
    frames[25]["events"] = [pick, baron]
    frames[28]["events"] = [late_kill]
    return participants, {"info": {"frames": frames}}


def test_turning_points_find_the_play_and_whose_it_was(trained) -> None:
    _, model, _ = trained
    participants, timeline = _hand_timeline()
    tp = winprob.turning_points(model, timeline, participants, team_id=100, participant_id=3)
    worst = tp["costly"][0]
    assert worst["minute"] == 25.0
    assert worst["swing"] < 0
    assert worst["fault"] == "you"
    assert worst["caught_alone"] is True
    assert worst["enemy_objectives"] == ["baron"]
    assert "Baron" in worst["title"]
    assert worst["your_part"] <= 0
    assert worst["win_prob_after"] < worst["win_prob_before"]
    assert all(p["swing"] > 0 for p in tp["gains"])
    # From the teammate's side the same play is costly but not their fault.
    mate = winprob.turning_points(model, timeline, participants, team_id=100, participant_id=1)
    assert next(p for p in mate["costly"] if p["minute"] == 25.0)["fault"] == "team"


def test_play_descriptions() -> None:
    ev = winprob.TeamEvent
    play = [
        ev(0, "kill_diff", 200, "kill", victim=3),
        ev(1, "kill_diff", 100, "kill"),
        ev(2, "kill_diff", 200, "kill"),
        ev(3, "tower_diff", 200, "tower"),
        ev(4, "tower_diff", 200, "tower"),
    ]
    title, detail = winprob._describe_play(play, 100, you_died=True, died_before=False)
    assert title == "Lost a 1-for-2 fight, then the enemy took 2 towers"
    assert detail == "You died in it."
    title, _ = winprob._describe_play([ev(0, "baron_diff", 100, "baron")], 100, False, False)
    assert title == "Your team took Baron"


def test_respawned_player_is_not_blamed_for_a_later_play(trained) -> None:
    _, model, _ = trained
    participants, timeline = _hand_timeline()
    # An early death 30s before an enemy dragon: at 4 minutes the death timer is long over.
    early = {"type": "CHAMPION_KILL", "timestamp": 4 * 60_000, "killerId": 7, "victimId": 3}
    dragon = {
        "type": "ELITE_MONSTER_KILL",
        "timestamp": 4 * 60_000 + 35_000,
        "monsterType": "DRAGON",
        "killerTeamId": 200,
    }
    timeline["info"]["frames"][4]["events"] = [early, dragon]
    tp = winprob.turning_points(model, timeline, participants, team_id=100, participant_id=3)
    play = next((p for p in tp["costly"] if p["minute"] == 4.58), None)
    assert play is None or (play["dead_before"] is False and play["fault"] == "team")
    assert winprob.respawn_ms(4 * 60_000) < 35_000 <= winprob.respawn_ms(25 * 60_000)
