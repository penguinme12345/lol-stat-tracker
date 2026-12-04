"""Tags for a single game ("Untouchable", "Harvest Moon", ...), each tied to one stat and a fixed bar.

Bars are per role where roles differ a lot (supports don't farm, junglers CS differently). Every tag carries the
rule and the game's own number, so the site can show exactly why it was given.
"""

from __future__ import annotations

from typing import Any

MAX_TAGS = 5


def _num(features: dict[str, Any], key: str) -> float | None:
    value = features.get(key)
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _signed(x: float) -> str:
    return f"{x:+,.0f}"


# Farming bar (CS per minute) by role. Supports are skipped.
CS_GOOD = {"TOP": 7.5, "JUNGLE": 6.5, "MIDDLE": 8.0, "BOTTOM": 8.5}
CS_LOW = {"TOP": 5.0, "JUNGLE": 4.0, "MIDDLE": 5.5, "BOTTOM": 6.0}
# Vision score per minute.
VISION_GOOD = {"UTILITY": 2.6, "JUNGLE": 1.6}
VISION_GOOD_DEFAULT = 1.2
VISION_LOW = {"UTILITY": 1.2, "JUNGLE": 0.7}
VISION_LOW_DEFAULT = 0.4


def tags(features: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Up to MAX_TAGS tags for one game, most notable first. tone: good | bad | neutral."""
    f = features or {}
    role = str(f.get("role") or "")
    win = bool(f.get("win"))
    minutes = _num(f, "duration_min") or 0
    out: list[tuple[int, dict[str, Any]]] = []

    def add(priority: int, label: str, tone: str, rule: str, value: str) -> None:
        out.append((priority, {"label": label, "tone": tone, "rule": rule, "value": value}))

    deaths = _num(f, "deaths")
    kills = _num(f, "kills") or 0
    assists = _num(f, "assists") or 0
    if deaths == 0 and minutes >= 15 and kills + assists >= 3:
        add(1, "Untouchable", "good", "No deaths (15+ minute game, 3+ takedowns)", f"{kills:.0f}/0/{assists:.0f}")
    elif deaths is not None and deaths >= 10:
        add(2, "Grey Screen Tourist", "bad", "Died 10 or more times", f"{deaths:.0f} deaths")

    share = _num(f, "damage_share")
    if share is not None and share >= 0.3:
        add(1, "Carry Mode", "good", "30%+ of your team's damage to champions", _pct(share))

    multi = _num(f, "multikill_score")
    if multi is not None and multi >= 2:
        add(2, "Chain Reaction", "good", "A triple kill or better, or two double kills", f"score {multi:.0f}")

    gd15 = _num(f, "gold_diff_15")
    if gd15 is not None and f.get("opponent_found", 1):
        if gd15 >= 1000 and not win:
            add(1, "Lead Slipped", "bad", "Lost after leading your lane opponent by 1,000+ gold at 15", _signed(gd15))
        elif gd15 <= -1000 and win:
            add(1, "Comeback", "good", "Won after trailing your lane opponent by 1,000+ gold at 15", _signed(gd15))
        elif gd15 >= 1000:
            add(3, "Lane Conqueror", "good", "1,000+ gold ahead of your lane opponent at 15", _signed(gd15))
        elif gd15 <= -1000:
            add(3, "Rough Lane", "bad", "1,000+ gold behind your lane opponent at 15", _signed(gd15))

    solo = _num(f, "solo_kills")
    if solo is not None and solo >= 3:
        add(2, "Solo Slayer", "good", "3+ solo kills", f"{solo:.0f} solo kills")

    kp = _num(f, "kill_participation")
    if kp is not None:
        if kp >= 0.7:
            add(3, "Everywhere at Once", "good", "Part of 70%+ of your team's kills", _pct(kp))
        elif kp < 0.3 and minutes >= 15:
            add(4, "Off the Grid", "bad", "Part of under 30% of your team's kills", _pct(kp))

    cs = _num(f, "cs_per_min")
    if cs is not None and role in CS_GOOD:
        if cs >= CS_GOOD[role]:
            add(4, "Harvest Moon", "good", f"{CS_GOOD[role]}+ CS per minute as {role.lower()}", f"{cs:.1f}/min")
        elif cs < CS_LOW[role] and minutes >= 15:
            add(5, "Starving", "bad", f"Under {CS_LOW[role]} CS per minute as {role.lower()}", f"{cs:.1f}/min")

    vision = _num(f, "vision_per_min")
    if vision is not None:
        good = VISION_GOOD.get(role, VISION_GOOD_DEFAULT)
        low = VISION_LOW.get(role, VISION_LOW_DEFAULT)
        if vision >= good:
            add(4, "Torchbearer", "good", f"{good}+ vision score per minute", f"{vision:.2f}/min")
        elif vision < low and minutes >= 15:
            add(5, "Lights Out", "bad", f"Under {low} vision score per minute", f"{vision:.2f}/min")

    early = _num(f, "deaths_before_15")
    if early is not None and early >= 3:
        add(3, "Rough Start", "bad", "Died 3+ times before 15 minutes", f"{early:.0f} deaths")

    first_blood = _num(f, "first_blood_participation")
    if first_blood:
        add(5, "First Strike", "neutral", "Took part in first blood", "yes")

    turrets = _num(f, "turret_participation_rate")
    if turrets is not None and turrets >= 0.5:
        add(5, "Tower Toppler", "good", "Helped take half or more of your team's towers", _pct(turrets))

    dragons = _num(f, "dragon_participation_rate")
    if dragons is not None and dragons >= 0.75:
        add(5, "Dragon Rider", "good", "Helped take 75%+ of your team's dragons", _pct(dragons))

    wards = _num(f, "control_wards_per_game")
    if wards is not None and wards >= 4:
        add(6, "Lamplighter", "good", "Bought 4+ control wards", f"{wards:.0f} wards")

    out.sort(key=lambda item: item[0])
    return [tag for _, tag in out[:MAX_TAGS]]
