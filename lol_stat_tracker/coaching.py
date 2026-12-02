"""Coaching: turns a player's games (plus the population models, when they exist) into plain-language advice.

Replaces coaching_engine_v2. Every claim here is either a direct comparison (your average vs. players at your rank,
your last 10 games vs. the 10 before) or comes from a model that has passed its held-out tests. Model-based numbers
are left out when no model has earned them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# What we coach on
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stat:
    label: str
    direction: int  # +1: higher is better
    fmt: str  # "int", "dec", "pct", "signed"
    tip: str
    step: float  # a realistic improvement to aim for when there's no benchmark


# Things the player controls. Champion, teammates and game length are deliberately absent.
CONTROLLABLE: dict[str, Stat] = {
    "deaths_before_15": Stat(
        "deaths before 15 minutes",
        -1,
        "dec",
        "Track the enemy jungler, ward before you push, and back when you're low instead of staying for one more wave.",
        0.7,
    ),
    "deaths": Stat(
        "deaths per game",
        -1,
        "dec",
        "Before each fight, ask whether you know where the enemy jungler and mid are. If not, don't be the closest one.",
        1.0,
    ),
    "cs_10": Stat(
        "CS at 10 minutes",
        1,
        "int",
        "Last-hit every minion in the first 10 minutes; practice in a custom game until 70 by 10 feels normal.",
        8,
    ),
    "cs_per_min": Stat(
        "CS per minute",
        1,
        "dec",
        "Between fights, go back to a side wave or your jungle camps instead of grouping with nothing to do.",
        0.6,
    ),
    "gold_diff_10": Stat(
        "gold lead over your lane opponent at 10",
        1,
        "signed",
        "Trade when your opponent goes for a last hit, and take plates when their jungler shows on the other side.",
        150,
    ),
    "kill_participation": Stat(
        "kill participation",
        1,
        "pct",
        "When your team groups for dragon or a fight, shove your wave and join instead of farming alone.",
        0.06,
    ),
    "vision_per_min": Stat(
        "vision score per minute",
        1,
        "dec",
        "Use your trinket on cooldown, buy a control ward every back, and clear wards before objectives.",
        0.2,
    ),
    "control_wards_per_game": Stat(
        "control wards per game",
        1,
        "dec",
        "Buy one control ward every time you back and place it near the next objective.",
        1.0,
    ),
    "dragon_participation_rate": Stat(
        "dragon participation",
        1,
        "pct",
        "Look at the dragon timer at every back and be there 30 seconds before it spawns.",
        0.1,
    ),
    "damage_per_min": Stat(
        "damage to champions per minute",
        1,
        "int",
        "In fights, keep hitting the closest safe target instead of waiting for the perfect engage.",
        60,
    ),
}

# Fewer games than this in a group and a win/loss comparison is too noisy to use.
MIN_GROUP = 5
# Smallest standardized win/loss difference worth coaching on from a player's own games alone.
MIN_EFFECT = 0.3


def describe(stat: str, value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    fmt = CONTROLLABLE[stat].fmt if stat in CONTROLLABLE else "dec"
    if fmt == "int":
        return f"{value:.0f}"
    if fmt == "pct":
        return f"{value * 100:.0f}%"
    if fmt == "signed":
        return f"{value:+.0f}"
    return f"{value:.1f}"


def _better(stat: str, a: float, b: float) -> bool:
    return (a - b) * CONTROLLABLE[stat].direction > 0


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------


def win_loss_effect(df: pd.DataFrame, stat: str) -> float | None:
    """Standardized difference between wins and losses, signed so positive means 'better in wins'."""
    if stat not in df or "win" not in df:
        return None
    values = pd.to_numeric(df[stat], errors="coerce")
    wins, losses = values[df["win"] == 1].dropna(), values[df["win"] == 0].dropna()
    if len(wins) < MIN_GROUP or len(losses) < MIN_GROUP:
        return None
    pooled = math.sqrt((wins.var(ddof=1) + losses.var(ddof=1)) / 2)
    if not pooled or math.isnan(pooled):
        return None
    return float((wins.mean() - losses.mean()) / pooled * CONTROLLABLE[stat].direction)


def choose_focus(
    df: pd.DataFrame, comparison: dict[str, Any] | None, drivers: dict[str, float]
) -> dict[str, Any] | None:
    """The one controllable habit with the biggest gap, weighted by how much it matters for winning."""
    by_stat = {s["stat"]: s for s in (comparison or {}).get("stats", [])}
    best: tuple[float, dict[str, Any]] | None = None
    for stat in CONTROLLABLE:
        if stat not in df:
            continue
        values = pd.to_numeric(df[stat], errors="coerce").dropna()
        if len(values) < MIN_GROUP:
            continue
        recent = values.tail(20)
        you = float(recent.mean())
        effect = win_loss_effect(df, stat)
        bench = by_stat.get(stat)
        if bench:
            gap = max(0.0, (50 - bench["better_than_pct"]) / 50)  # 0 at typical, 1 at the bottom
            target = bench["median"]
            compare = "rank"
        else:
            wins = pd.to_numeric(df.loc[df["win"] == 1, stat], errors="coerce").dropna()
            if len(wins) < MIN_GROUP or not _better(stat, float(wins.mean()), you):
                continue
            # Without rank data, only coach on habits that clearly differ between this player's wins and losses.
            if effect is None or effect < MIN_EFFECT:
                continue
            target = float(wins.mean())
            sd = float(values.std(ddof=1) or 0)
            gap = min(1.0, abs(target - you) / sd) if sd else 0.0
            compare = "wins"
        if gap <= 0 or not _better(stat, target, you):
            continue
        weight = 1.0 + 2.0 * drivers.get(stat, 0.0) + max(effect or 0.0, 0.0)
        score = gap * weight
        if best is None or score > best[0]:
            best = (
                score,
                {
                    "stat": stat,
                    "you": you,
                    "games": len(recent),
                    "target": target,
                    "compare": compare,
                    "effect": effect,
                },
            )
    if best is None:
        return None
    pick = best[1]
    info = CONTROLLABLE[pick["stat"]]
    # Aim for a realistic step, not the whole gap at once.
    gap = pick["target"] - pick["you"]
    goal = pick["you"] + math.copysign(min(abs(gap), info.step), gap)
    against = "players at your rank" if pick["compare"] == "rank" else "your own wins"
    return {
        **pick,
        "label": info.label,
        "goal": goal,
        "headline": _headline(pick["stat"], goal),
        "why": (
            f"Over your last {pick['games']} games you average {describe(pick['stat'], pick['you'])} {info.label}; "
            f"{against} average {describe(pick['stat'], pick['target'])}."
        ),
        "tip": info.tip,
        "fmt": info.fmt,
        "direction": info.direction,
    }


def _headline(stat: str, goal: float) -> str:
    info = CONTROLLABLE[stat]
    if info.direction < 0:
        return f"Get your {info.label} down to {describe(stat, goal)}"
    return f"Get your {info.label} up to {describe(stat, goal)}"


def progress(df: pd.DataFrame, stat: str, window: int = 10) -> dict[str, Any]:
    """How the focus stat moved: last `window` games vs. the `window` before, plus a rolling series for a chart."""
    values = pd.to_numeric(df[stat], errors="coerce")
    rolling = values.rolling(5, min_periods=3).mean()
    series = [
        {"game": int(i + 1), "value": None if math.isnan(v) else float(v)} for i, v in enumerate(rolling.to_numpy())
    ]
    recent = values.tail(window).dropna()
    previous = values.iloc[-2 * window : -window].dropna() if len(values) > window else pd.Series(dtype=float)
    out: dict[str, Any] = {"series": series, "recent": float(recent.mean()) if len(recent) else None}
    if len(previous) >= MIN_GROUP and len(recent) >= MIN_GROUP:
        out["previous"] = float(previous.mean())
        delta = (out["recent"] - out["previous"]) * CONTROLLABLE[stat].direction
        noise = float(values.std(ddof=1) or 0) / math.sqrt(window)
        out["trend"] = "improving" if delta > noise else "slipping" if delta < -noise else "steady"
    else:
        out["previous"] = None
        out["trend"] = None
    return out


def strengths_and_weaknesses(comparison: dict[str, Any] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not comparison:
        return [], []
    who = _who(comparison)
    rows = [s for s in comparison.get("stats", []) if s["stat"] in CONTROLLABLE]
    ranked = sorted(rows, key=lambda s: s["better_than_pct"], reverse=True)

    def item(s: dict[str, Any]) -> dict[str, Any]:
        pct = round(s["better_than_pct"])
        label = CONTROLLABLE[s["stat"]].label
        return {
            "stat": s["stat"],
            "better_than_pct": s["better_than_pct"],
            "text": f"Your {label} ({describe(s['stat'], s['you'])}) beats {pct}% of {who}' games.",
        }

    strengths = [item(s) for s in ranked if s["better_than_pct"] >= 60][:3]
    weaknesses = [item(s) for s in reversed(ranked) if s["better_than_pct"] <= 40][:3]
    return strengths, weaknesses


ROLE_PLURAL = {
    "TOP": "top laners",
    "JUNGLE": "junglers",
    "MIDDLE": "mid laners",
    "BOTTOM": "bot laners",
    "UTILITY": "supports",
}


def _who(comparison: dict[str, Any]) -> str:
    tier = comparison.get("tier", "ALL")
    role = ROLE_PLURAL.get(comparison.get("role", ""), "players")
    return role if tier == "ALL" else f"{tier.title()} {role}"


def form(df: pd.DataFrame) -> dict[str, Any]:
    results = df["win"].astype(int).tolist()
    last = results[-10:]
    streak = 0
    for r in reversed(results):
        if r != results[-1]:
            break
        streak += 1
    kind = "win" if results and results[-1] == 1 else "loss"
    previous = results[-20:-10]
    text = f"{sum(last)} wins in your last {len(last)} games"
    if len(previous) >= MIN_GROUP:
        text += f" (vs {sum(previous)} in the {len(previous)} before)"
    if streak >= 3:
        text += f", on a {streak}-game {kind} streak"
    return {
        "last": last,
        "wins": sum(last),
        "games": len(last),
        "streak": streak,
        "streak_kind": kind,
        "text": text + ".",
    }


# ---------------------------------------------------------------------------
# Model-based pieces (only when a model has earned it)
# ---------------------------------------------------------------------------


def personal_adjustment(y: np.ndarray, p_expected: np.ndarray) -> dict[str, Any] | None:
    """How much more (or less) the player wins than the population model expects from their stats.

    The gap is what the stats don't capture: teammates, draft, shot-calling, clutch plays. Its interval comes from
    the binomial spread of the results, so a small sample gives an honest wide range.
    """
    n = len(y)
    if n < 15:
        return None
    expected = float(p_expected.mean())
    actual = float(y.mean())
    se = math.sqrt(float((p_expected * (1 - p_expected)).sum())) / n
    gap = actual - expected
    low, high = gap - 1.645 * se, gap + 1.645 * se
    if low > 0:
        text = (
            f"You win {gap * 100:.0f}% more games than players with your stats usually do, "
            f"so something your stats don't show (shot-calling, teamwork, clutch plays) is working."
        )
    elif high < 0:
        text = (
            f"You win {-gap * 100:.0f}% fewer games than players with your stats usually do. "
            f"Look at what happens after you get ahead: late deaths and missed objectives don't always show in averages."
        )
    else:
        text = "You win about as often as players with your stats usually do."
    return {
        "expected_win_rate": expected,
        "actual_win_rate": actual,
        "gap": gap,
        "low": low,
        "high": high,
        "games": n,
        "text": text,
    }


def what_ifs(
    predict: Any,
    games: pd.DataFrame,
    comparison: dict[str, Any] | None,
    max_items: int = 3,
) -> list[dict[str, Any]]:
    """For habits below the typical value at the player's rank: the model's win-chance change if the player hit it.

    Each game keeps its own variation; only the average moves. This is what the model associates with the change,
    which is correlation learned from many games, not a guarantee.
    """
    if comparison is None or games.empty:
        return []
    base = float(np.mean(predict(games)))
    out = []
    for s in comparison.get("stats", []):
        stat = s["stat"]
        if stat not in CONTROLLABLE or stat not in games or not _better(stat, s["median"], s["you"]):
            continue
        shifted = games.copy()
        values = pd.to_numeric(shifted[stat], errors="coerce")
        shifted[stat] = (values + (s["median"] - s["you"])).clip(lower=0 if stat != "gold_diff_10" else None)
        delta = float(np.mean(predict(shifted))) - base
        if delta < 0.01:
            continue
        label = CONTROLLABLE[stat].label
        out.append(
            {
                "stat": stat,
                "from": s["you"],
                "to": s["median"],
                "win_rate_delta": delta,
                "text": (
                    f"Matching the typical {label} ({describe(stat, s['median'])} instead of "
                    f"{describe(stat, s['you'])}) goes with about {delta * 100:.0f} more wins per 100 games."
                ),
            }
        )
    out.sort(key=lambda w: w["win_rate_delta"], reverse=True)
    return out[:max_items]


# ---------------------------------------------------------------------------
# Per-game explanations
# ---------------------------------------------------------------------------


def contributions_linear(pipeline: Any, rows: pd.DataFrame, reference: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Exact SHAP values for a logistic regression: coefficient x (value - average value over `reference`)."""
    pre = pipeline.named_steps["preprocess"]
    coef = pipeline.named_steps["lr"].coef_[0]

    def dense(frame: pd.DataFrame) -> np.ndarray:
        t = pre.transform(frame)
        return t.toarray() if hasattr(t, "toarray") else np.asarray(t, dtype=float)

    centers = dense(reference).mean(axis=0)
    return list(pre.get_feature_names_out()), (dense(rows) - centers) * coef


def contributions_lightgbm(pipeline: Any, rows: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """TreeSHAP values from LightGBM itself (pred_contrib), in log-odds, per transformed column."""
    pre = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["lgbm"]
    transformed = pre.transform(rows)
    contrib = model.predict(transformed, pred_contrib=True)
    return list(pre.get_feature_names_out()), np.asarray(contrib)[:, :-1]  # last column is the base value


def _original(name: str) -> str:
    """'num__deaths' -> 'deaths'; 'cat__diff_reference_lane' -> 'diff_reference'."""
    stem = name.split("__", 1)[-1]
    for col in ("diff_reference", "opponent_resolution_quality", "champion", "role"):
        if stem.startswith(col + "_") or stem == col:
            return col
    return stem


# Stats a per-game explanation may name: (label, format, direction). Composite indices and context-only columns
# (game length, champion, how the lane opponent was matched) are left out because they don't tell the player
# what to do differently.
EXPLAINABLE: dict[str, tuple[str, str, int]] = {
    "kills": ("Kills", "int", 1),
    "deaths": ("Deaths", "int", -1),
    "assists": ("Assists", "int", 1),
    "kda": ("KDA", "dec", 1),
    "cs_per_min": ("CS per minute", "dec", 1),
    "damage_per_min": ("Damage per minute", "int", 1),
    "gold_per_min": ("Gold per minute", "int", 1),
    "vision_per_min": ("Vision per minute", "dec", 1),
    "kill_participation": ("Kill participation", "pct", 1),
    "team_damage_share": ("Share of team damage", "pct", 1),
    "damage_share": ("Share of team damage", "pct", 1),
    "gold_share": ("Share of team gold", "pct", 1),
    "gold_diff_10": ("Gold vs lane opponent at 10 min", "signed", 1),
    "gold_diff_15": ("Gold vs lane opponent at 15 min", "signed", 1),
    "xp_diff_10": ("XP vs lane opponent at 10 min", "signed", 1),
    "xp_diff_15": ("XP vs lane opponent at 15 min", "signed", 1),
    "cs_diff_10": ("CS vs lane opponent at 10 min", "signed", 1),
    "cs_diff_15": ("CS vs lane opponent at 15 min", "signed", 1),
    "level_diff_15": ("Levels vs lane opponent at 15 min", "signed", 1),
    "gold_diff_5_to_10": ("Gold gained on your opponent, 5 to 10 min", "signed", 1),
    "gold_diff_10_to_15": ("Gold gained on your opponent, 10 to 15 min", "signed", 1),
    "deaths_before_15": ("Deaths before 15 min", "int", -1),
    "late_game_deaths_post20": ("Deaths after 20 min", "int", -1),
    "first_death_time_min": ("Minute of your first death", "int", 1),
    "deaths_before_dragon_60s": ("Deaths in the minute before a dragon", "int", -1),
    "deaths_before_baron_60s": ("Deaths in the minute before a baron", "int", -1),
    "solo_kills": ("Solo kills", "int", 1),
    "control_wards_per_game": ("Control wards bought", "int", 1),
    "dragon_participation_rate": ("Dragons you helped take", "pct", 1),
    "baron_participation_rate": ("Barons you helped take", "pct", 1),
    "turret_participation_rate": ("Towers you helped take", "pct", 1),
}


def _describe_explained(key: str, value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    fmt = EXPLAINABLE[key][1]
    return {"int": f"{value:.0f}", "pct": f"{value * 100:.0f}%", "signed": f"{value:+.0f}"}.get(fmt, f"{value:.1f}")


def explain_games(
    names: list[str],
    contributions: np.ndarray,
    rows: pd.DataFrame,
    typical: dict[str, float],
    top: int = 3,
) -> list[dict[str, Any]]:
    """Top factors for and against the player in each game, in plain words.

    A factor is only listed when the stat itself agrees: "helped" needs a better-than-typical value and "hurt" a
    worse one. Tree models can credit a below-typical stat through interactions, which reads as nonsense to a player.
    """
    grouped: dict[str, np.ndarray] = {}
    for i, name in enumerate(names):
        key = _original(name)
        grouped[key] = grouped.get(key, 0) + contributions[:, i]
    keys = [k for k in grouped if k in EXPLAINABLE]
    matrix = np.column_stack([grouped[k] for k in keys]) if keys else np.zeros((len(rows), 0))
    out = []
    for r in range(len(rows)):
        order = np.argsort(matrix[r])

        def factor(j: int, sign: int, r: int = r) -> dict[str, Any] | None:
            key = keys[j]
            if matrix[r, j] * sign <= 0.02:
                return None
            value = pd.to_numeric(rows.iloc[r].get(key), errors="coerce")
            value = None if pd.isna(value) else float(value)
            usual = typical.get(key)
            if value is None or usual is None or (value - usual) * EXPLAINABLE[key][2] * sign <= 0:
                return None
            return {
                "feature": key,
                "label": EXPLAINABLE[key][0],
                "value": value,
                "typical": usual,
                "value_text": _describe_explained(key, value),
                "typical_text": _describe_explained(key, usual),
                "impact": float(matrix[r, j]),
            }

        helped = [f for f in (factor(j, 1) for j in order[::-1]) if f][:top]
        hurt = [f for f in (factor(j, -1) for j in order) if f][:top]
        out.append({"helped": helped, "hurt": hurt})
    return out


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------


def performance_score(comparison: dict[str, Any] | None, df: pd.DataFrame) -> dict[str, Any]:
    """0-100. With rank data: the average 'better than X% of games' over the benchmark stats. Else none."""
    if comparison and comparison.get("stats"):
        score = float(np.mean([s["better_than_pct"] for s in comparison["stats"]]))
        return {
            "value": round(score),
            "basis": "rank",
            "text": f"50 is a typical game for {_who(comparison)}; you're at {round(score)}.",
        }
    return {"value": None, "basis": None, "text": "Appears once the site has enough games from players at your rank."}


def summary(
    focus: dict[str, Any] | None, frm: dict[str, Any], score: dict[str, Any], adjustment: dict[str, Any] | None
) -> str:
    parts = [frm["text"]]
    if score.get("value") is not None:
        parts.append(f"Overall you're at {score['value']} on a scale where 50 is typical for your rank.")
    if focus:
        parts.append(f"The habit most worth fixing: {focus['headline'].lower()}. {focus['why']}")
    if adjustment and (adjustment["low"] > 0 or adjustment["high"] < 0):
        parts.append(adjustment["text"])
    return " ".join(parts)


def build(
    df: pd.DataFrame,
    comparison: dict[str, Any] | None,
    drivers: dict[str, float],
    adjustment: dict[str, Any] | None,
    what_if_items: list[dict[str, Any]],
    evidence: dict[str, Any],
    model_source: str | None,
) -> dict[str, Any]:
    """The coaching payload shown on the Coaching and Overview pages."""
    df = df.sort_values("timestamp").reset_index(drop=True) if "timestamp" in df else df
    # Rank benchmarks cover one role, so the focus goal and its progress use only that role's games.
    role_df = df
    if comparison and "role" in df:
        role_df = df[df["role"] == comparison.get("role")].reset_index(drop=True)
    focus = choose_focus(role_df, comparison, drivers)
    if focus:
        focus["progress"] = progress(role_df, focus["stat"])
    strengths, weaknesses = strengths_and_weaknesses(comparison)
    frm = form(df)
    score = performance_score(comparison, df)
    return {
        "summary": summary(focus, frm, score, adjustment),
        "performance": score,
        "focus": focus,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "form": frm,
        "what_ifs": what_if_items,
        "personal_adjustment": adjustment,
        "evidence": evidence,
        "model_source": model_source,
    }
