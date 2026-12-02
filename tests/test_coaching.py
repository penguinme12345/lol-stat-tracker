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
    df = games(seed=1)
    focus = coaching.choose_focus(df, None, drivers={})
    assert focus is not None and focus["compare"] == "wins"
    assert focus["stat"] in {"deaths_before_15", "deaths"}


def test_another_habit_that_separates_wins_beats_deaths() -> None:
    # Deaths always rise in losses, so a habit that separates wins from losses about as well comes first.
    rng = np.random.default_rng(4)
    df = games(n=60, seed=4)
    df["vision_per_min"] = np.where(df["win"] == 1, 1.0, 0.6) + rng.normal(0, 0.15, len(df))
    focus = coaching.choose_focus(df, None, drivers={})
    assert focus["stat"] == "vision_per_min"
    also = coaching.next_up(df, None, {}, focus)
    assert [a["stat"] for a in also] == ["deaths_before_15"]


def test_noise_habits_need_more_than_chance_without_rank_data() -> None:
    df = games(n=10, seed=2)
    df["cs_per_min"] = np.where(df["win"] == 1, 7.6, 7.4) + np.random.default_rng(0).normal(0, 0.4, len(df))
    assert all(c["stat"] != "cs_per_min" for c in coaching.focus_candidates(df, None, {}))


def test_one_idea_per_family() -> None:
    df = games()
    comp = comparison_for(df)
    comp["stats"].append({**comp["stats"][0], "stat": "deaths", "median": 4.0, "better_than_pct": 5.0})
    stats = [c["stat"] for c in coaching.focus_candidates(df, comp, {})]
    assert len([s for s in stats if s in {"deaths", "deaths_before_15"}]) == 1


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
    assert explained[worst]["hurt"][0]["feature"] in {"gold_diff_15", "deaths_before_15"}
    named = {f["feature"] for e in explained.values() for f in e["helped"] + e["hurt"]}
    assert not named & {"kills", "deaths", "assists", "kda"}


def test_explanations_never_credit_a_worse_than_typical_stat() -> None:
    rows = pd.DataFrame({"vision_per_min": [0.4, 1.2], "deaths_before_15": [4.0, 0.0], "aggression_index": [1.0, 1.0]})
    names = ["num__vision_per_min", "num__deaths_before_15", "num__aggression_index"]
    # The model credits low vision in game 0 (an interaction); that must not show as "helped".
    contrib = np.array([[0.5, -0.4, 0.9], [0.3, 0.2, -0.9]])
    typical = {"vision_per_min": 0.8, "deaths_before_15": 1.0, "aggression_index": 0.0}
    out = coaching.explain_games(names, contrib, rows, typical=typical)
    assert out[0]["helped"] == [] and [f["feature"] for f in out[0]["hurt"]] == ["deaths_before_15"]
    assert [f["feature"] for f in out[1]["helped"]] == ["vision_per_min", "deaths_before_15"]
    assert out[1]["helped"][0]["label"] == "Vision per minute" and out[1]["hurt"] == []


def test_explanations_skip_kills_deaths_and_kda() -> None:
    rows = pd.DataFrame({"deaths": [9.0], "kda": [0.8], "cs_per_min": [5.0]})
    contrib = np.array([[-2.0, -1.0, -0.3]])
    out = coaching.explain_games(
        ["num__deaths", "num__kda", "num__cs_per_min"], contrib, rows, {"deaths": 4.0, "kda": 3.0, "cs_per_min": 7.0}
    )
    assert [f["feature"] for f in out[0]["hurt"]] == ["cs_per_min"]


def test_rank_focus_uses_only_the_benchmark_role() -> None:
    mid = games(n=30)
    # Many off-role games with very few early deaths would hide the mid-lane problem if mixed in.
    top = games(n=30, seed=3, deaths_early=0.2).assign(role="TOP", match_id=lambda d: "T" + d["match_id"])
    top["timestamp"] = top["timestamp"] + 10_000_000_000
    payload = coaching.build(pd.concat([mid, top]), comparison_for(mid), {}, None, [], {"reliability": "low"}, None)
    assert payload["focus"]["stat"] == "deaths_before_15"
    assert payload["focus"]["you"] > 2.0
    assert len(payload["focus"]["progress"]["series"]) == 30


# ---------------------------------------------------------------------------
# How deaths happen
# ---------------------------------------------------------------------------


def _timeline(events: list[dict], minutes: int = 30, blue_lead: int = 0) -> dict:
    frames = []
    for minute in range(minutes + 1):
        pfs = {str(p): {"totalGold": 500 + 400 * minute + (blue_lead if p <= 5 else 0)} for p in range(1, 11)}
        frames.append(
            {
                "timestamp": minute * 60_000,
                "participantFrames": pfs,
                "events": [e for e in events if e["timestamp"] // 60_000 == minute],
            }
        )
    return {"info": {"frames": frames}}


def test_death_patterns_from_a_timeline() -> None:
    from lol_stat_tracker.timeline import death_patterns

    me, ms = 3, 60_000
    events = [
        # Caught by two enemies deep on red's side, nobody from blue anywhere near.
        {
            "type": "CHAMPION_KILL",
            "timestamp": 8 * ms,
            "victimId": me,
            "killerId": 7,
            "assistingParticipantIds": [8],
            "position": {"x": 11_000, "y": 10_000},
        },
        # A fair 1v1 lost in mid.
        {
            "type": "CHAMPION_KILL",
            "timestamp": 12 * ms,
            "victimId": me,
            "killerId": 8,
            "position": {"x": 7400, "y": 7400},
        },
        # A teamfight: a teammate gets a kill five seconds later. Red takes dragon a minute after.
        {
            "type": "CHAMPION_KILL",
            "timestamp": 20 * ms,
            "victimId": me,
            "killerId": 9,
            "assistingParticipantIds": [10],
            "position": {"x": 9800, "y": 4400},
            "shutdownBounty": 450,
        },
        {"type": "CHAMPION_KILL", "timestamp": 20 * ms + 5000, "victimId": 9, "killerId": 1},
        {"type": "ELITE_MONSTER_KILL", "timestamp": 21 * ms, "monsterType": "DRAGON", "killerTeamId": 200},
        # Blue's own dragon doesn't count.
        {"type": "ELITE_MONSTER_KILL", "timestamp": 12 * ms + 30_000, "monsterType": "DRAGON", "killerTeamId": 100},
    ]
    out = death_patterns(_timeline(events, blue_lead=400), me, 100)
    assert out == {
        "deaths_caught_alone": 1,
        "deaths_solo_lost": 1,
        "deaths_enemy_side": 1,
        "deaths_before_enemy_objective": 1,
        "deaths_while_ahead": 1,  # 5 x 400 = 2,000 team gold lead at minute 20
        "shutdowns_given": 1,
    }
    # Red's point of view: the same spot at (11000, 10000) is their own side.
    red = death_patterns(
        _timeline([{**events[0], "victimId": 8, "killerId": 2, "assistingParticipantIds": [3]}]), 8, 200
    )
    assert red["deaths_enemy_side"] == 0 and red["deaths_caught_alone"] == 1


def _with_patterns(df: pd.DataFrame, caught: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()
    for key in coaching.DEATH_PATTERNS:
        out[key] = rng.poisson(0.3, len(out)).astype(float)
    out["deaths_caught_alone"] = rng.poisson(caught, len(out)).astype(float)
    out["deaths"] = out["deaths"].clip(lower=out["deaths_caught_alone"] + 0.5)
    return out


def test_death_focus_names_how_the_deaths_happen() -> None:
    df = _with_patterns(games(), caught=1.8)
    comp = comparison_for(df)
    comp["death_means"] = {k: 0.3 for k in coaching.DEATH_PATTERNS} | {"deaths_caught_alone": 0.6, "deaths": 4.5}
    payload = coaching.build(df, comp, {"deaths_before_15": 1.0}, None, [], {"reliability": "low"}, None)
    deaths = payload["deaths"]
    assert deaths["compare"] == "rank" and deaths["top"] == "deaths_caught_alone"
    assert deaths["patterns"][0]["stat"] == "deaths_caught_alone" and deaths["patterns"][0]["stands_out"]
    assert "Gold mid laners average 0.6" in deaths["patterns"][0]["text"]
    focus = payload["focus"]
    assert focus["stat"] == "deaths_caught_alone" and focus["headline"].startswith("Stop getting caught alone")
    assert focus["target"] == 0.6 and focus["target"] <= focus["goal"] < focus["you"]
    assert focus["progress"]["series"] and focus["tip"] == coaching.DEATH_PATTERNS["deaths_caught_alone"].tip
    # The habits after the focus come from other families.
    assert all(n["stat"] not in {"deaths", "deaths_before_15"} for n in payload["next_up"])


def test_death_breakdown_without_rank_data_uses_wins_and_needs_a_real_gap() -> None:
    df = _with_patterns(games(), caught=0.3)
    out = coaching.death_breakdown(df, None)
    assert out["compare"] == "wins"
    assert all(p["compare"] == "wins" and "in your wins" in p["text"] for p in out["patterns"])
    # Nothing is unusually common here, so no pattern is singled out.
    assert (
        out["top"] is None or out["patterns"][0]["you"] - out["patterns"][0]["typical"] >= coaching.MIN_PATTERN_EXCESS
    )


def test_what_ifs_keep_one_death_stat() -> None:
    df = games()
    comp = comparison_for(df)
    comp["stats"].append({**comp["stats"][0], "stat": "deaths", "you": float(df["deaths"].mean()), "median": 2.0})

    def predict(frame: pd.DataFrame) -> np.ndarray:
        x = frame["deaths_before_15"].to_numpy() + frame["deaths"].to_numpy()
        return 1 / (1 + np.exp(0.5 * (x - 4.0)))

    stats = [i["stat"] for i in coaching.what_ifs(predict, df, comp)]
    assert len([s for s in stats if s in {"deaths", "deaths_before_15"}]) == 1


def test_against_own_wins_a_pattern_must_rise_faster_than_deaths() -> None:
    rng = np.random.default_rng(3)
    df = games(n=40, seed=1)
    # Every kind of death is twice as common in losses, exactly like deaths overall: nothing stands out.
    scale = np.where(df["win"] == 1, 1.0, 2.0)
    df["deaths"] = 3.0 * scale
    for key in coaching.DEATH_PATTERNS:
        df[key] = 0.3 * scale
    df["deaths_caught_alone"] = 1.5 * scale
    out = coaching.death_breakdown(df, None)
    assert out["compare"] == "wins" and out["top"] is None
    assert out["most_common"] == "deaths_caught_alone"
    focus = coaching.choose_focus(df, None, {}, out)
    assert focus["stat"] == "deaths_caught_alone" and "more than any other kind" in focus["why"]
    # Now enemy-side deaths triple in losses while deaths only double: that one stands out.
    df["deaths_enemy_side"] = np.where(df["win"] == 1, 0.3, 0.9) + rng.normal(0, 0.01, len(df))
    assert coaching.death_breakdown(df, None)["top"] == "deaths_enemy_side"


def test_games_without_a_timeline_leave_death_patterns_unknown() -> None:
    from lol_stat_tracker.timeline import extract_timeline_features

    row = extract_timeline_features(None, 3, 8, 100, 30.0)
    assert all(row[k] is None for k in coaching.DEATH_PATTERNS)
    # Such games are left out of the averages instead of counting as games with no deaths of each kind.
    df = _with_patterns(games(), caught=2.0)
    with_gaps = df.copy()
    with_gaps.loc[with_gaps.index[-5:], list(coaching.DEATH_PATTERNS)] = None
    full = coaching.death_breakdown(df.iloc[:-5], None)
    gapped = coaching.death_breakdown(with_gaps, None)
    assert gapped["games"] == full["games"]
    caught = {p["stat"]: p["you"] for p in gapped["patterns"]}["deaths_caught_alone"]
    assert caught == pytest.approx({p["stat"]: p["you"] for p in full["patterns"]}["deaths_caught_alone"])
