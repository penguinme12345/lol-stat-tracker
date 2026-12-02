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
    # Stats in the same family say the same thing; only one of them is coached at a time.
    family: str = ""


# Things the player controls. Champion, teammates and game length are deliberately absent.
CONTROLLABLE: dict[str, Stat] = {
    "deaths_before_15": Stat(
        "deaths before 15 minutes",
        -1,
        "dec",
        "Track the enemy jungler, ward before you push, and back when you're low instead of staying for one more wave.",
        0.7,
        "deaths",
    ),
    "deaths": Stat(
        "deaths per game",
        -1,
        "dec",
        "Before each fight, ask whether you know where the enemy jungler and mid are. If not, don't be the closest one.",
        1.0,
        "deaths",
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
        "lane",
    ),
    "xp_diff_10": Stat(
        "XP lead over your lane opponent at 10",
        1,
        "signed",
        "Stay in XP range of every wave, even when you can't last-hit safely, and time your backs with a pushed wave.",
        150,
        "lane",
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
    "turret_participation_rate": Stat(
        "tower participation",
        1,
        "pct",
        "After you win a fight or take an objective, hit the nearest tower before you back.",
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

# A habit is "below typical" at or under this "better than X% of games" mark.
WEAK_PCT = 40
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


# Deaths go up in every lost game, so a win/loss gap in deaths is partly the loss itself, not a habit. Their score
# is scaled down so other habits get a fair look, and a death focus is narrowed to how the deaths happen.
DEATH_FAMILY_WEIGHT = 0.5


def _family(stat: str) -> str:
    return CONTROLLABLE[stat].family or stat


def focus_candidates(
    df: pd.DataFrame, comparison: dict[str, Any] | None, drivers: dict[str, float]
) -> list[dict[str, Any]]:
    """Every controllable habit with a real gap, best first: gap weighted by how much it matters for winning."""
    by_stat = {s["stat"]: s for s in (comparison or {}).get("stats", [])}
    scored: list[tuple[float, dict[str, Any]]] = []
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
            # Only habits clearly below typical (the same line as "what's holding you back").
            if bench["better_than_pct"] > WEAK_PCT:
                continue
            gap = (50 - bench["better_than_pct"]) / 50  # 0 at typical, 1 at the bottom
            target = bench["median"]
            compare = "rank"
        else:
            wins = pd.to_numeric(df.loc[df["win"] == 1, stat], errors="coerce").dropna()
            if len(wins) < MIN_GROUP or not _better(stat, float(wins.mean()), you):
                continue
            # Without rank data, only coach on habits that clearly differ between this player's wins and losses:
            # big enough to matter, and bigger than chance would give with this many games (one-sided 95%).
            n_losses = int(pd.to_numeric(df.loc[df["win"] == 0, stat], errors="coerce").notna().sum())
            noise = 1.645 * math.sqrt(1 / len(wins) + 1 / max(n_losses, 1))
            if effect is None or effect < max(MIN_EFFECT, noise):
                continue
            target = float(wins.mean())
            sd = float(values.std(ddof=1) or 0)
            gap = min(1.0, abs(target - you) / sd) if sd else 0.0
            compare = "wins"
        if gap <= 0 or not _better(stat, target, you):
            continue
        is_death = _family(stat) == "deaths"
        weight = 1.0 + 2.0 * drivers.get(stat, 0.0) + (0.0 if is_death else max(effect or 0.0, 0.0))
        score = gap * weight * (DEATH_FAMILY_WEIGHT if is_death else 1.0)
        scored.append(
            (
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
        )
    scored.sort(key=lambda item: item[0], reverse=True)
    out, seen = [], set()
    for score, pick in scored:
        if _family(pick["stat"]) in seen:
            continue
        seen.add(_family(pick["stat"]))
        out.append({**pick, "score": score})
    return out


def _describe_focus(pick: dict[str, Any]) -> dict[str, Any]:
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


def choose_focus(
    df: pd.DataFrame,
    comparison: dict[str, Any] | None,
    drivers: dict[str, float],
    deaths: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """The one controllable habit most worth fixing. A death focus becomes the specific way the player dies."""
    candidates = focus_candidates(df, comparison, drivers)
    if not candidates:
        return None
    pick = candidates[0]
    if _family(pick["stat"]) == "deaths" and deaths and (deaths.get("top") or deaths.get("most_common")):
        return _death_focus(deaths, pick)
    return _describe_focus(pick)


def next_up(
    df: pd.DataFrame,
    comparison: dict[str, Any] | None,
    drivers: dict[str, float],
    focus: dict[str, Any] | None,
    limit: int = 2,
    deaths: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The next habits after the focus, each from a different family, so the advice isn't one idea repeated."""
    taken = set()
    if focus:
        taken.add(_family(focus["stat"]) if focus["stat"] in CONTROLLABLE else "deaths")
    out = []
    for pick in focus_candidates(df, comparison, drivers):
        if _family(pick["stat"]) in taken:
            continue
        if _family(pick["stat"]) == "deaths" and deaths and (deaths.get("top") or deaths.get("most_common")):
            item = _death_focus(deaths, pick)
        else:
            item = _describe_focus(pick)
        out.append({k: item[k] for k in ("stat", "label", "you", "target", "compare", "headline", "why", "tip", "fmt")})
        if len(out) >= limit:
            break
    return out


def _headline(stat: str, goal: float) -> str:
    info = CONTROLLABLE[stat]
    if info.direction < 0:
        return f"Get your {info.label} down to {describe(stat, goal)}"
    return f"Get your {info.label} up to {describe(stat, goal)}"


# ---------------------------------------------------------------------------
# How the deaths happen
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeathPattern:
    label: str  # "deaths caught alone", used in "1.4 deaths caught alone per game"
    title: str  # short name for a list
    headline: str  # focus headline
    tip: str


DEATH_PATTERNS: dict[str, DeathPattern] = {
    "deaths_caught_alone": DeathPattern(
        "deaths caught alone",
        "Caught alone by 2+ enemies",
        "Stop getting caught alone",
        "When two or more enemies are missing from the map, stay within reach of your team or inside your own "
        "wards. Push a side wave only while they're shown somewhere else.",
    ),
    "deaths_solo_lost": DeathPattern(
        "lost 1v1s",
        "Lost a 1v1",
        "Take fewer losing 1v1s",
        "Before you fight alone, compare levels, items and summoner spells. If you're behind on any of them, "
        "let the wave go and back off.",
    ),
    "deaths_enemy_side": DeathPattern(
        "deaths alone on the enemy's side of the map",
        "Alone on the enemy's side",
        "Stop dying alone past the river",
        "Only cross the river with a ward ahead of you or a teammate close by, and leave once your wave is pushed.",
    ),
    "deaths_before_enemy_objective": DeathPattern(
        "deaths right before an enemy objective",
        "Right before the enemy took an objective",
        "Stay alive before dragon, grubs and baron",
        "About a minute before an objective spawns, reset and walk there with your team instead of farming "
        "far away. Dying then hands it over for free.",
    ),
    "deaths_while_ahead": DeathPattern(
        "deaths while your team was ahead",
        "While your team was ahead",
        "Stop giving away leads",
        "When your team is ahead, fight inside your vision and around objectives. Let the enemy walk into you "
        "instead of chasing into fog.",
    ),
    "shutdowns_given": DeathPattern(
        "shutdowns given up",
        "Gave up a shutdown",
        "Stop giving up shutdowns",
        "With a bounty on you, back and spend it, then fight only next to your team. Your bounty is the enemy's "
        "comeback gold.",
    ),
}
# A pattern is worth pointing out when it's this much more common than the reference, per game.
MIN_PATTERN_EXCESS = 0.25
MIN_PATTERN_RATIO = 1.25
# With nothing standing out, a death focus names the most common kind when it explains this share of deaths.
MIN_COMMON_SHARE = 0.3


def death_breakdown(df: pd.DataFrame, comparison: dict[str, Any] | None, window: int = 20) -> dict[str, Any] | None:
    """How the player's deaths happen, per pattern, against players at their rank (or their own wins).

    Against rank averages a pattern stands out when it's clearly more common per game. Against the player's own
    wins every kind of death is more common in losses, so there a pattern only stands out when it rises faster
    than deaths overall.
    """
    cols = [k for k in DEATH_PATTERNS if k in df]
    if not cols or "deaths" not in df:
        return None
    games = df.dropna(subset=cols).tail(window)
    if len(games) < MIN_GROUP:
        return None
    deaths = float(pd.to_numeric(games["deaths"], errors="coerce").mean())
    if not deaths:
        return None
    rank_means = (comparison or {}).get("death_means") or {}
    wins = df.dropna(subset=cols)
    wins = wins[wins["win"] == 1] if "win" in wins else wins.iloc[0:0]
    use_wins = not rank_means and len(wins) >= MIN_GROUP
    wins_deaths = float(pd.to_numeric(wins["deaths"], errors="coerce").mean()) if use_wins else 0.0
    overall_ratio = deaths / wins_deaths if wins_deaths else None
    who = _who(comparison) if comparison else None
    patterns = []
    for key in cols:
        info = DEATH_PATTERNS[key]
        you = float(pd.to_numeric(games[key], errors="coerce").mean())
        typical: float | None = None
        compare = None
        if key in rank_means:
            typical, compare = float(rank_means[key]), "rank"
        elif use_wins:
            typical, compare = float(pd.to_numeric(wins[key], errors="coerce").mean()), "wins"
        stands_out = False
        if typical is not None and you - typical >= MIN_PATTERN_EXCESS:
            ratio = you / typical if typical else math.inf
            needed = MIN_PATTERN_RATIO * (overall_ratio or 1.0) if compare == "wins" else MIN_PATTERN_RATIO
            stands_out = ratio >= needed
        share = min(1.0, you / deaths)
        reference = ""
        if compare == "rank":
            reference = f"; {who} average {typical:.1f}"
        elif compare == "wins":
            reference = f"; in your wins it's {typical:.1f}"
        patterns.append(
            {
                "stat": key,
                "title": info.title,
                "you": you,
                "typical": typical,
                "compare": compare,
                "share": share,
                "stands_out": bool(stands_out),
                "text": f"{you:.1f} {info.label} per game ({share * 100:.0f}% of your deaths){reference}.",
            }
        )
    patterns.sort(
        key=lambda p: (p["stands_out"], p["you"] - (p["typical"] or 0) if p["stands_out"] else p["share"]), reverse=True
    )
    top = next((p["stat"] for p in patterns if p["stands_out"]), None)
    common = max(patterns, key=lambda p: p["share"])
    return {
        "games": int(len(games)),
        "deaths_per_game": deaths,
        "compare": "rank" if rank_means else ("wins" if use_wins else None),
        "patterns": patterns,
        "top": top,
        # The kind of death that explains the most of them, for a death focus when none clearly stands out.
        "most_common": common["stat"] if common["share"] >= MIN_COMMON_SHARE else None,
    }


def _death_focus(deaths: dict[str, Any], pick: dict[str, Any]) -> dict[str, Any]:
    key = deaths["top"] or deaths["most_common"]
    pattern = next(p for p in deaths["patterns"] if p["stat"] == key)
    info = DEATH_PATTERNS[key]
    you, typical, per_game = pattern["you"], pattern["typical"], deaths["deaths_per_game"]
    lead = (
        f"Over your last {deaths['games']} games, {you:.1f} of your {per_game:.1f} deaths a game "
        f"({pattern['share'] * 100:.0f}%) were {info.title[0].lower() + info.title[1:]}"
    )
    if pattern["stands_out"]:
        goal = you - min(you - typical, max(0.3, (you - typical) / 2))
        against = "players at your rank average" if pattern["compare"] == "rank" else "in your wins it's"
        why = f"{lead}; {against} {typical:.1f}."
    else:
        # Nothing to compare against that clearly differs: aim to cut the most common kind by a quarter.
        goal, typical = you - max(0.3, you * 0.25), None
        why = f"{lead}, more than any other kind."
    return {
        "stat": key,
        "you": you,
        "games": deaths["games"],
        "target": typical if typical is not None else goal,
        "compare": pattern["compare"] or "wins",
        "effect": pick.get("effect"),
        "label": info.label + " per game",
        "goal": max(goal, 0.0),
        "headline": f"{info.headline}: {max(goal, 0.0):.1f} a game or fewer",
        "why": why,
        "tip": info.tip,
        "fmt": "dec",
        "direction": -1,
    }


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
        direction = CONTROLLABLE[stat].direction if stat in CONTROLLABLE else -1  # death patterns: lower is better
        delta = (out["recent"] - out["previous"]) * direction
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
    weaknesses = [item(s) for s in reversed(ranked) if s["better_than_pct"] <= WEAK_PCT][:3]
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
    # One death stat at most: the rest say the same thing and would push other habits off the list.
    kept, families = [], set()
    for item in out:
        family = _family(item["stat"])
        if family in families:
            continue
        families.add(family)
        kept.append(item)
    return kept[:max_items]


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
# what to do differently. So are kills, deaths, assists and KDA: they move with the result itself, so "you died a
# lot in a lost game" crowds out the habits that led there. Deaths still show up through their timing.
EXPLAINABLE: dict[str, tuple[str, str, int]] = {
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
    deaths = death_breakdown(role_df, comparison)
    focus = choose_focus(role_df, comparison, drivers, deaths)
    if focus:
        focus["progress"] = progress(role_df, focus["stat"])
    also = next_up(role_df, comparison, drivers, focus, deaths=deaths)
    strengths, weaknesses = strengths_and_weaknesses(comparison)
    frm = form(df)
    score = performance_score(comparison, df)
    return {
        "summary": summary(focus, frm, score, adjustment),
        "performance": score,
        "focus": focus,
        "next_up": also,
        "deaths": deaths,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "form": frm,
        "what_ifs": what_if_items,
        "personal_adjustment": adjustment,
        "evidence": evidence,
        "model_source": model_source,
    }
