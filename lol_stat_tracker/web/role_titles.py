"""Role titles: a set of unlockable titles for each role, earned from your averages in that role's games only.

Every title is one average compared with one bar, so the rule on the card is the whole story. A role needs
MIN_ROLE_GAMES games before its titles can unlock; until then they show as locked with how many games are left.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

MIN_ROLE_GAMES = 5

ROLE_LABEL = {"TOP": "Top", "JUNGLE": "Jungle", "MIDDLE": "Mid", "BOTTOM": "Bot", "UTILITY": "Support"}


@dataclass(frozen=True)
class RoleTitle:
    key: str
    name: str
    flavor: str  # the fun line
    stat: str
    label: str  # what the stat is, in words
    op: str  # ">=" or "<="
    bar: float
    fmt: str  # pct | dec | int | signed
    kind: str = "skill"  # skill | quirk | curse
    rarity: str = "rare"


def _t(*args: Any, **kwargs: Any) -> RoleTitle:
    return RoleTitle(*args, **kwargs)


ROLE_TITLES: dict[str, list[RoleTitle]] = {
    "TOP": [
        _t(
            "top_bully",
            "Lane Landlord",
            "Your lane opponent pays rent.",
            "gold_diff_10",
            "gold lead at 10 min",
            ">=",
            400,
            "signed",
            rarity="epic",
        ),
        _t(
            "top_duelist",
            "Duel Addict",
            "Sees a 1v1, takes the 1v1.",
            "solo_kills",
            "solo kills per game",
            ">=",
            1.5,
            "dec",
            rarity="epic",
        ),
        _t(
            "top_taxman",
            "Tower Taxman",
            "Towers are just slow gold.",
            "turret_participation_rate",
            "share of team towers you helped take",
            ">=",
            0.35,
            "pct",
        ),
        _t(
            "top_plates",
            "Plate Inspector",
            "Checks every plate. Personally.",
            "plate_control_pct",
            "share of team tower plates",
            ">=",
            0.35,
            "pct",
        ),
        _t(
            "top_wall",
            "The Immovable Object",
            "Shows up, doesn't fall over.",
            "deaths",
            "deaths per game",
            "<=",
            3.5,
            "dec",
            rarity="epic",
        ),
        _t(
            "top_hulk",
            "Big Damage Energy",
            "Top lane, top of the damage chart.",
            "damage_share",
            "share of team damage",
            ">=",
            0.27,
            "pct",
            rarity="epic",
        ),
        _t(
            "top_island",
            "Island Nation",
            "Your team? Never heard of them.",
            "kill_participation",
            "kill participation",
            "<=",
            0.4,
            "pct",
            kind="quirk",
        ),
        _t("top_farm", "Wave Hoarder", "Every minion belongs to you.", "cs_per_min", "CS per minute", ">=", 7.5, "dec"),
        _t(
            "top_gap",
            "Top Gap (Wrong Side)",
            "Down gold at 10 more often than not.",
            "gold_diff_10",
            "gold lead at 10 min",
            "<=",
            -400,
            "signed",
            kind="curse",
        ),
    ],
    "JUNGLE": [
        _t(
            "jg_dragon",
            "Dragon Tamer",
            "The dragons know your name.",
            "dragon_participation_rate",
            "share of team dragons you helped take",
            ">=",
            0.7,
            "pct",
            rarity="epic",
        ),
        _t(
            "jg_baron",
            "Baron's Landlord",
            "Purple worm, paid in full.",
            "baron_participation_rate",
            "share of team barons you helped take",
            ">=",
            0.6,
            "pct",
        ),
        _t(
            "jg_gank",
            "Gank Machine",
            "Every lane is your lane.",
            "kill_participation",
            "kill participation",
            ">=",
            0.68,
            "pct",
            rarity="epic",
        ),
        _t(
            "jg_vacuum",
            "Camp Vacuum",
            "If it spawns, it's yours.",
            "cs_per_min",
            "CS per minute (camps included)",
            ">=",
            6.0,
            "dec",
        ),
        _t(
            "jg_tempo",
            "Tempo Thief",
            "Up gold on the enemy jungler by 10.",
            "gold_diff_10",
            "gold lead at 10 min",
            ">=",
            300,
            "signed",
        ),
        _t(
            "jg_hoover",
            "Ward Hoover",
            "Clears wards like camps.",
            "vision_control_ratio",
            "enemy wards cleared per ward placed",
            ">=",
            0.5,
            "dec",
        ),
        _t(
            "jg_wanted",
            "Wanted Poster",
            "Wins jungle duels for fun.",
            "solo_kills",
            "solo kills per game",
            ">=",
            1.0,
            "dec",
        ),
        _t(
            "jg_ghost",
            "Missing Person",
            "The laners are still waiting.",
            "kill_participation",
            "kill participation",
            "<=",
            0.5,
            "pct",
            kind="curse",
        ),
        _t(
            "jg_lost",
            "Lost in the Woods",
            "The enemy jungler found you first.",
            "deaths_before_15",
            "deaths before 15 min",
            ">=",
            2.0,
            "dec",
            kind="curse",
        ),
    ],
    "MIDDLE": [
        _t(
            "mid_roam",
            "Roam Lord",
            "Mid is just a starting point.",
            "kill_participation",
            "kill participation",
            ">=",
            0.65,
            "pct",
            rarity="epic",
        ),
        _t(
            "mid_kingpin",
            "Mid Kingpin",
            "The center of the map runs through you.",
            "gold_diff_10",
            "gold lead at 10 min",
            ">=",
            400,
            "signed",
            rarity="epic",
        ),
        _t("mid_wizard", "Wave Wizard", "Waves vanish, gold appears.", "cs_per_min", "CS per minute", ">=", 8.0, "dec"),
        _t(
            "mid_protag",
            "Main Character Energy",
            "A third of the team's damage. Minimum.",
            "damage_share",
            "share of team damage",
            ">=",
            0.3,
            "pct",
            rarity="epic",
        ),
        _t(
            "mid_backline",
            "Backline Problem",
            "Takes the kills that matter.",
            "kill_share",
            "share of team kills",
            ">=",
            0.3,
            "pct",
        ),
        _t(
            "mid_slippery",
            "Slippery",
            "Tough to catch, tougher to kill.",
            "deaths",
            "deaths per game",
            "<=",
            3.5,
            "dec",
            rarity="epic",
        ),
        _t(
            "mid_lights",
            "Torch Bearer",
            "A mid laner who wards. Rare species.",
            "vision_per_min",
            "vision score per minute",
            ">=",
            0.9,
            "dec",
        ),
        _t(
            "mid_feed",
            "Mid or Feed (Feed)",
            "You picked option two.",
            "deaths",
            "deaths per game",
            ">=",
            7.0,
            "dec",
            kind="curse",
        ),
        _t(
            "mid_paper",
            "Paper Mage",
            "Folds before 15 minutes.",
            "deaths_before_15",
            "deaths before 15 min",
            ">=",
            1.5,
            "dec",
            kind="curse",
        ),
    ],
    "BOTTOM": [
        _t(
            "bot_printer",
            "Money Printer",
            "Gold goes brrr.",
            "gold_per_min",
            "gold per minute",
            ">=",
            450,
            "int",
            rarity="epic",
        ),
        _t(
            "bot_lawyer",
            "Last-Hit Lawyer",
            "Objection: that minion is mine.",
            "cs_per_min",
            "CS per minute",
            ">=",
            8.5,
            "dec",
            rarity="epic",
        ),
        _t(
            "bot_hyper",
            "Hypercarry",
            "The team carries you to 3 items. You carry the rest.",
            "damage_share",
            "share of team damage",
            ">=",
            0.3,
            "pct",
            rarity="epic",
        ),
        _t(
            "bot_toppler",
            "Tower Toppler",
            "Towers fear the auto-attack.",
            "turret_participation_rate",
            "share of team towers you helped take",
            ">=",
            0.4,
            "pct",
        ),
        _t(
            "bot_ks",
            "KS Accusation Pending",
            "Your support has questions.",
            "kill_share",
            "share of team kills",
            ">=",
            0.33,
            "pct",
            kind="quirk",
        ),
        _t(
            "bot_2v2",
            "Lane Champions",
            "Up gold on the enemy carry by 10.",
            "gold_diff_10",
            "gold lead at 10 min",
            ">=",
            300,
            "signed",
        ),
        _t(
            "bot_safe", "Untouchable", "Stays at max range, stays alive.", "deaths", "deaths per game", "<=", 4.0, "dec"
        ),
        _t(
            "bot_dispenser",
            "Free Gold Dispenser",
            "The enemy jungler's favourite stop.",
            "deaths_before_15",
            "deaths before 15 min",
            ">=",
            2.0,
            "dec",
            kind="curse",
        ),
    ],
    "UTILITY": [
        _t(
            "sup_lighthouse",
            "Lighthouse Keeper",
            "Lights up the whole map.",
            "vision_per_min",
            "vision score per minute",
            ">=",
            2.0,
            "dec",
            rarity="epic",
        ),
        _t(
            "sup_patron",
            "Pink Ward Patron",
            "Spends real gold on wards. A hero.",
            "control_wards_per_game",
            "control wards per game",
            ">=",
            3.0,
            "dec",
        ),
        _t(
            "sup_assist",
            "Assist Machine",
            "Never the kill, always the reason.",
            "assists",
            "assists per game",
            ">=",
            13,
            "dec",
            rarity="epic",
        ),
        _t(
            "sup_everywhere",
            "Everywhere at Once",
            "In almost every kill your team gets.",
            "kill_participation",
            "kill participation",
            ">=",
            0.7,
            "pct",
            rarity="epic",
        ),
        _t(
            "sup_escort",
            "Dragon Escort",
            "Walks the jungler to every dragon.",
            "dragon_participation_rate",
            "share of team dragons you helped take",
            ">=",
            0.4,
            "pct",
        ),
        _t(
            "sup_secret_adc",
            "Secretly the ADC",
            "Your carry has noticed.",
            "kill_share",
            "share of team kills",
            ">=",
            0.2,
            "pct",
            kind="quirk",
        ),
        _t(
            "sup_ward_hunter",
            "Ward Exterminator",
            "Enemy wards last about 4 seconds.",
            "vision_control_ratio",
            "enemy wards cleared per ward placed",
            ">=",
            0.4,
            "dec",
        ),
        _t(
            "sup_low_maint",
            "Low Maintenance",
            "Protects others, survives too.",
            "deaths",
            "deaths per game",
            "<=",
            4.5,
            "dec",
        ),
        _t(
            "sup_blind",
            "Lights Off",
            "Wards are free, you know.",
            "vision_per_min",
            "vision score per minute",
            "<",
            1.2,
            "dec",
            kind="curse",
        ),
    ],
}


def _fmt(value: float, fmt: str) -> str:
    if fmt == "pct":
        return f"{value:.0%}"
    if fmt == "int":
        return f"{value:,.0f}"
    if fmt == "signed":
        return f"{value:+,.0f}"
    return f"{value:.1f}"


def _bar_text(t: RoleTitle) -> str:
    words = {">=": "or more", "<=": "or less", "<": "or less"}[t.op]
    bar = _fmt(t.bar, t.fmt)
    if t.op == "<":
        return f"Average {t.label} under {bar}"
    return f"Average {t.label} {bar} {words}"


def _passes(t: RoleTitle, value: float) -> bool:
    if t.op == ">=":
        return value >= t.bar
    if t.op == "<=":
        return value <= t.bar
    return value < t.bar


def _progress(t: RoleTitle, value: float) -> float:
    """0-1 toward the bar. For 'lower is better' bars the ratio flips; signed bars count from zero."""
    if t.kind == "curse":
        return 0.0
    if t.op == ">=":
        return value / t.bar if t.bar > 0 else (1.0 if value >= t.bar else 0.0)
    return t.bar / value if value > 0 else 1.0


def titles(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Every role title, earned or locked, for the codex. Uses each role's games only."""
    out: list[dict[str, Any]] = []
    roles = df["role"] if "role" in df else pd.Series(dtype=str)
    for role, specs in ROLE_TITLES.items():
        games = df[roles == role]
        n = len(games)
        for t in specs:
            column = pd.to_numeric(games[t.stat], errors="coerce").dropna() if t.stat in games else pd.Series()
            enough = n >= MIN_ROLE_GAMES and len(column) >= MIN_ROLE_GAMES
            value = float(column.mean()) if len(column) else None
            earned = bool(enough and value is not None and _passes(t, value))
            if not enough:
                shown = f"{n} of {MIN_ROLE_GAMES} {ROLE_LABEL[role]} games played"
                progress = 0.0 if t.kind == "curse" else min(n / MIN_ROLE_GAMES, 1.0) * 0.5
            else:
                shown = _fmt(value, t.fmt)
                progress = _progress(t, value)
            out.append(
                {
                    "key": t.key,
                    "name": t.name,
                    "flavor": t.flavor,
                    "rule": f"{_bar_text(t)}, as {ROLE_LABEL[role]} ({MIN_ROLE_GAMES}+ games)",
                    "earned": earned,
                    "value": shown,
                    "kind": t.kind,
                    "rarity": t.rarity if earned else None,
                    "progress": round(max(0.0, min(1.0, progress)), 3),
                    "group": role,
                }
            )
    return out
