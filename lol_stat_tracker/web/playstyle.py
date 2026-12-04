"""Playstyle wheel, RPG class, and titles: a game-like layer over the real stats.

Everything here is a threshold on a number the player can see. The wheel scores each axis 0-100 as "better than
this share of players in your role at your rank" (from the shared benchmarks), the class comes from the wheel's two
strongest axes, and every title says which stat earned it and what the bar is.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from lol_stat_tracker.ml import population
from lol_stat_tracker.web import role_titles

# Bump when the shape or the titles change, so stored reports are rebuilt on their next view.
PLAYSTYLE_VERSION = 2

# A role needs this many games before it gets its own wheel.
MIN_ROLE_GAMES = 5

# The wheel's spokes. Each axis averages "better than X%" over its stats (direction is in BENCHMARK_STATS).
AXES: list[dict[str, Any]] = [
    {"key": "combat", "label": "Firepower", "stats": ["damage_per_min"], "blurb": "Damage to champions per minute."},
    {
        "key": "aggression",
        "label": "Aggression",
        "stats": ["solo_kills", "kill_share"],
        "blurb": "Solo kills and your share of your team's kills.",
    },
    {
        "key": "laning",
        "label": "Laning",
        "stats": ["gold_diff_10", "xp_diff_10"],
        "blurb": "Gold and XP lead over your lane opponent at 10 minutes.",
    },
    {
        "key": "farming",
        "label": "Farming",
        "stats": ["cs_per_min", "cs_10"],
        "blurb": "CS per minute and CS at 10 minutes.",
    },
    {
        "key": "vision",
        "label": "Vision",
        "stats": ["vision_per_min", "control_wards_per_game"],
        "blurb": "Vision score per minute and control wards bought.",
    },
    {
        "key": "objectives",
        "label": "Objectives",
        "stats": ["dragon_participation_rate", "turret_participation_rate"],
        "blurb": "Share of your team's dragons and towers you helped take.",
    },
    {
        "key": "teamplay",
        "label": "Teamwork",
        "stats": ["kill_participation"],
        "blurb": "Share of your team's kills you were part of.",
    },
    {
        "key": "survival",
        "label": "Survival",
        "stats": ["deaths", "deaths_before_15"],
        "blurb": "Fewer deaths, and fewer before 15 minutes.",
    },
]
AXIS_BY_KEY = {a["key"]: a for a in AXES}

# RPG class from the strongest axis (flavoured by role), and an adjective from the second strongest.
CLASSES = {
    "combat": "Warlord",
    "aggression": "Reaper",
    "laning": "Vanguard",
    "farming": "Harvester",
    "vision": "Oracle",
    "objectives": "Siegebreaker",
    "teamplay": "Tactician",
    "survival": "Sentinel",
}
ROLE_CLASSES: dict[str, dict[str, str]] = {
    "TOP": {
        "combat": "Juggernaut",
        "aggression": "Duelist",
        "laning": "Lane Tyrant",
        "farming": "Wave Hoarder",
        "vision": "Island Watchman",
        "objectives": "Splitpusher",
        "teamplay": "Teleport Hero",
        "survival": "Bulwark",
    },
    "JUNGLE": {
        "combat": "Apex Predator",
        "aggression": "Gank Goblin",
        "laning": "Tempo Thief",
        "farming": "Full-Clear Machine",
        "vision": "Shadow Stalker",
        "objectives": "Beastmaster",
        "teamplay": "Puppet Master",
        "survival": "Forest Ghost",
    },
    "MIDDLE": {
        "combat": "Archmage",
        "aggression": "Assassin",
        "laning": "Mid Tyrant",
        "farming": "Wave Wizard",
        "vision": "Fog Walker",
        "objectives": "Siege Mage",
        "teamplay": "Roamer",
        "survival": "Escape Artist",
    },
    "BOTTOM": {
        "combat": "Hypercarry",
        "aggression": "Gunslinger",
        "laning": "Lane Bully",
        "farming": "Money Printer",
        "vision": "Lookout",
        "objectives": "Tower Toppler",
        "teamplay": "Team Cannon",
        "survival": "Untouchable",
    },
    "UTILITY": {
        "combat": "Battle Mage",
        "aggression": "Rogue Support",
        "laning": "Lane Bodyguard",
        "farming": "Secret ADC",
        "vision": "Lighthouse Keeper",
        "objectives": "Objective Escort",
        "teamplay": "Guardian Angel",
        "survival": "Immortal Medic",
    },
}
ADJECTIVES = {
    "combat": "Hard-Hitting",
    "aggression": "Bloodthirsty",
    "laning": "Bullying",
    "farming": "Gold-Hungry",
    "vision": "All-Seeing",
    "objectives": "Tower-Toppling",
    "teamplay": "Ride-or-Die",
    "survival": "Unkillable",
}
# One-liner: what the best axis says about you, then what the weakest one does.
STRONG_LINES = {
    "combat": "Hits like a truck",
    "aggression": "Picks fights and wins them",
    "laning": "Bullies whoever is across the lane",
    "farming": "Farms like rent is due",
    "vision": "Sees everything coming",
    "objectives": "Never met a tower they liked",
    "teamplay": "Always shows up for the team",
    "survival": "Almost impossible to kill",
}
WEAK_LINES = {
    "combat": "the damage could hit harder",
    "aggression": "waits for fights instead of starting them",
    "laning": "bleeds a little in lane",
    "farming": "leaves gold lying on the map",
    "vision": "plays with the lights off",
    "objectives": "forgets the towers exist",
    "teamplay": "goes missing when the team fights",
    "survival": "visits the grey screen a lot",
}
# What to do about the weakest axis, one short sentence each.
AXIS_FIX = {
    "combat": "Trade more: use your spells on champions when a minion wave isn't the only target.",
    "aggression": "Look for one solo kill a game: fight when you're a level or item ahead.",
    "laning": "Win the first 10 minutes: last hit every minion and trade when they go for CS.",
    "farming": "Catch side waves between fights. Aim for 1 more CS every minute.",
    "vision": "Buy a control ward every back and use your trinket off cooldown.",
    "objectives": "Be at dragon and towers when they're up, instead of farming far away.",
    "teamplay": "Group when your team groups. Join fights before they start, not after.",
    "survival": "Before you walk forward, count the enemies you can see. Missing ones are near you.",
}
GRADES = [(85, "S"), (70, "A"), (50, "B"), (30, "C"), (0, "D")]


def grade(score: float) -> str:
    return next(letter for floor, letter in GRADES if score >= floor)


def _role_wheel(benchmarks: dict[str, Any], games: pd.DataFrame, role: str, tier: str | None) -> dict[str, Any] | None:
    comparison = population.compare_player(
        benchmarks, games, role, tier, {**population.BENCHMARK_STATS, **population.WHEEL_ONLY_STATS}
    )
    if comparison is None:
        return None
    by_stat = {row["stat"]: row for row in comparison["stats"]}
    axes = []
    for axis in AXES:
        rows = [by_stat[s] for s in axis["stats"] if s in by_stat]
        if not rows:
            axes.append(
                {
                    "key": axis["key"],
                    "label": axis["label"],
                    "blurb": axis["blurb"],
                    "score": None,
                    "grade": None,
                    "stats": [],
                }
            )
            continue
        score = sum(r["better_than_pct"] for r in rows) / len(rows)
        axes.append(
            {
                "key": axis["key"],
                "label": axis["label"],
                "blurb": axis["blurb"],
                "score": round(score, 1),
                "grade": grade(score),
                "stats": [
                    {
                        "stat": r["stat"],
                        "you": r["you"],
                        "median": r["median"],
                        "better_than_pct": round(r["better_than_pct"], 1),
                        "higher_is_better": r["higher_is_better"],
                    }
                    for r in rows
                ],
            }
        )
    scored = [a for a in axes if a["score"] is not None]
    if len(scored) < 3:
        return None
    level = round(sum(a["score"] for a in scored) / len(scored))
    return {
        "role": role,
        "games": comparison["your_games"],
        "tier": comparison["tier"],
        "exact_tier": comparison["exact_tier"],
        "population_games": comparison["population_games"],
        "axes": axes,
        "level": level,
        "class": player_class(scored, role),
    }


def _class_noun(axis: str, role: str | None) -> str:
    return ROLE_CLASSES.get(role or "", CLASSES).get(axis, CLASSES[axis])


def player_class(scored_axes: list[dict[str, Any]], role: str | None = None) -> dict[str, Any]:
    """'Bloodthirsty Juggernaut': the class is the best axis (in your role's words), the adjective the second best.

    `name` and `tagline` are for fun; `why` says exactly which numbers picked them.
    """
    ranked = sorted(scored_axes, key=lambda a: -a["score"])
    top, second, weakest = ranked[0], ranked[1], ranked[-1]
    spread = top["score"] - weakest["score"]
    base = {"top": top["key"], "second": second["key"], "weakest": weakest["key"], "fix": AXIS_FIX[weakest["key"]]}
    if top["score"] < 50:
        return {
            **base,
            "name": "Apprentice",
            "tagline": "Still writing the origin story. Every stat has room to grow.",
            "why": f"No axis is above average yet; your best is {top['label']} at {top['score']:.0f}.",
        }
    if spread <= 20 and weakest["score"] >= 55:
        return {
            **base,
            "name": "Paragon",
            "tagline": "Good at everything. Annoying to play against.",
            "why": f"Every axis is at least {weakest['score']:.0f}, within {spread:.0f} points of each other.",
        }
    noun = _class_noun(top["key"], role)
    if weakest["score"] >= 55:
        tagline = f"{STRONG_LINES[top['key']]}, and has no obvious weak spot."
    else:
        tagline = f"{STRONG_LINES[top['key']]}, but {WEAK_LINES[weakest['key']]}."
    return {
        **base,
        "name": f"{ADJECTIVES[second['key']]} {noun}",
        "tagline": tagline,
        "why": (
            f"{noun} because {top['label']} is your best axis ({top['score']:.0f}); "
            f"{ADJECTIVES[second['key']].lower()} because {second['label']} is next ({second['score']:.0f}). "
            f"Weakest: {weakest['label']} ({weakest['score']:.0f})."
        ),
    }


# ---------------------------------------------------------------------------
# Titles
# ---------------------------------------------------------------------------

AXIS_TITLES = {
    "combat": ("Heavy Hitter", "Firepower"),
    "aggression": ("Headhunter", "Aggression"),
    "laning": ("Lane Warden", "Laning"),
    "farming": ("Gold Baron", "Farming"),
    "vision": ("Eagle Eye", "Vision"),
    "objectives": ("Siege Engine", "Objectives"),
    "teamplay": ("Hive Mind", "Teamwork"),
    "survival": ("Hard to Kill", "Survival"),
}
AXIS_TITLE_BAR = 75
# The fun line under each general title.
FLAVOR = {
    "combat": "Your damage numbers need a seatbelt.",
    "aggression": "Collects kills like trading cards.",
    "laning": "Lane phase is your home turf.",
    "farming": "Every minion is a paycheck.",
    "vision": "Nothing moves without you knowing.",
    "objectives": "Towers fall when you look at them.",
    "teamplay": "Wherever the fight is, you're there.",
    "survival": "The respawn timer forgot your name.",
    "glass_cannon": "Deletes people. Also gets deleted.",
    "hot_streak": "Don't touch anything. It's working.",
    "cold_streak": "Maybe one more isn't the move.",
    "climber": "The ladder only goes one way.",
    "signature": "You and this champion have history.",
    "arsenal": "Ask you to play anything. Anything.",
    "lone_wolf": "Plays their own game, on their own map.",
    "comeback": "Down bad at 15, up at the nexus.",
    "closer": "Get a lead, end the game. Simple.",
    "lead_leaker": "The lead was right here a minute ago.",
    "ghost": "Barely dies before 15. Barely seen, either.",
    "chain": "One kill is never enough.",
    "lamplighter": "Keeps a pink ward in every pocket.",
    "respawn": "Spends a lot of time in the shop screen.",
    "marathon": "Every game is a 40-minute epic.",
    "speedrun": "Games end early when you're winning.",
    "coinflip": "Heads you win, tails you lose. Perfectly.",
    "one_role": "Knows exactly where they belong.",
    "fill": "Plays every role. Sometimes on purpose.",
}
ROLE_PLURAL = {
    "TOP": "top laners",
    "JUNGLE": "junglers",
    "MIDDLE": "mid laners",
    "BOTTOM": "bot laners",
    "UTILITY": "supports",
}


def _rarity(score: float) -> str:
    return "legendary" if score >= 92 else "epic" if score >= 84 else "rare"


def _title(
    key: str,
    name: str,
    rule: str,
    earned: bool,
    value: str,
    kind: str = "skill",
    rarity: str = "common",
    progress: float | None = None,
) -> dict[str, Any]:
    """kind: skill (a strength), quirk (a habit, not good or bad) or curse (a weakness worth fixing)."""
    return {
        "key": key,
        "name": name,
        "flavor": FLAVOR.get(key.removeprefix("axis_") if key.startswith("axis_") else key, ""),
        "group": "general",
        "rule": rule,
        "earned": bool(earned),
        "value": value,
        "kind": kind,
        "rarity": rarity if earned else None,
        # 0-1 toward earning it, for locked titles in the codex.
        "progress": None if progress is None else round(max(0.0, min(1.0, progress)), 3),
    }


def _streak(results: list[int]) -> tuple[int, str | None]:
    """Current streak from results in time order (oldest first)."""
    if not results:
        return 0, None
    last = results[-1]
    n = 0
    for r in reversed(results):
        if r != last:
            break
        n += 1
    return n, ("win" if last else "loss")


def titles(df: pd.DataFrame, wheel: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Every title in the codex, earned or not, with the rule and the player's number."""
    out: list[dict[str, Any]] = []
    axes = {a["key"]: a for a in (wheel or {}).get("axes", []) if a["score"] is not None}
    role_name = ROLE_PLURAL.get((wheel or {}).get("role", ""), "players")
    for key, (name, label) in AXIS_TITLES.items():
        axis = axes.get(key)
        score = axis["score"] if axis else None
        out.append(
            _title(
                f"axis_{key}",
                name,
                f"{label} score {AXIS_TITLE_BAR}+ (better than {AXIS_TITLE_BAR}% of {role_name} at your rank)",
                score is not None and score >= AXIS_TITLE_BAR,
                "no data" if score is None else f"{score:.0f}",
                rarity=_rarity(score or 0),
                progress=None if score is None else score / AXIS_TITLE_BAR,
            )
        )
    if axes.get("combat") and axes.get("survival"):
        fire, surv = axes["combat"]["score"], axes["survival"]["score"]
        out.append(
            _title(
                "glass_cannon",
                "Glass Cannon",
                "Firepower 65+ and Survival 35 or lower",
                fire >= 65 and surv <= 35,
                f"Firepower {fire:.0f}, Survival {surv:.0f}",
                kind="quirk",
                rarity="rare",
            )
        )

    if df.empty:
        return out
    games = len(df)
    ordered = df.sort_values("timestamp") if "timestamp" in df else df
    results = [int(x) for x in ordered["win"].tolist()]
    win_rate = sum(results) / games

    streak, kind = _streak(results)
    out.append(
        _title(
            "hot_streak",
            "On Fire",
            "Win 3 games in a row (current streak)",
            kind == "win" and streak >= 3,
            f"{streak} {kind or ''} streak".strip(),
            rarity="epic" if streak >= 5 else "rare",
            progress=(streak / 3) if kind == "win" else 0,
        )
    )
    out.append(
        _title(
            "cold_streak",
            "Tilt Warning",
            "Lose 3 games in a row (current streak)",
            kind == "loss" and streak >= 3,
            f"{streak} {kind or ''} streak".strip(),
            kind="curse",
        )
    )
    out.append(
        _title(
            "climber",
            "Ladder Climber",
            "Win rate 55%+ over 15 or more games",
            games >= 15 and win_rate >= 0.55,
            f"{win_rate:.0%} in {games}",
            rarity="epic" if win_rate >= 0.6 else "rare",
            progress=min(games / 15, win_rate / 0.55),
        )
    )

    champs = ordered["champion"].value_counts()
    top_share = float(champs.iloc[0] / games)
    out.append(
        _title(
            "signature",
            f"{champs.index[0]} Devotee",
            "One champion in 40%+ of your games (8+ games)",
            games >= 8 and top_share >= 0.4,
            f"{top_share:.0%} {champs.index[0]}",
            kind="quirk",
            progress=top_share / 0.4,
        )
    )
    out.append(
        _title(
            "arsenal",
            "Wide Arsenal",
            "8 or more different champions played",
            len(champs) >= 8,
            f"{len(champs)} champions",
            kind="quirk",
            progress=len(champs) / 8,
        )
    )

    kp = float(pd.to_numeric(ordered.get("kill_participation"), errors="coerce").mean())
    out.append(
        _title("lone_wolf", "Lone Wolf", "Average kill participation under 40%", kp < 0.4, f"{kp:.0%}", kind="quirk")
    )

    if "gold_diff_15" in ordered:
        gd15 = pd.to_numeric(ordered["gold_diff_15"], errors="coerce")
        comebacks = int(((gd15 <= -1000) & (ordered["win"] == 1)).sum())
        out.append(
            _title(
                "comeback",
                "Comeback Artist",
                "Win 2+ games after being 1,000+ gold behind your opponent at 15",
                comebacks >= 2,
                f"{comebacks} comebacks",
                rarity="epic" if comebacks >= 4 else "rare",
                progress=comebacks / 2,
            )
        )
        ahead = ordered[gd15 >= 1000]
        closed = float(ahead["win"].mean()) if len(ahead) else 0.0
        out.append(
            _title(
                "closer",
                "Closer",
                "Win 75%+ of games you lead by 1,000+ gold at 15 (5+ such games)",
                len(ahead) >= 5 and closed >= 0.75,
                f"{closed:.0%} of {len(ahead)}",
                rarity="rare",
                progress=min(len(ahead) / 5, closed / 0.75 if closed else 0),
            )
        )
        thrown = int(((gd15 >= 1000) & (ordered["win"] == 0)).sum())
        out.append(
            _title(
                "lead_leaker",
                "Lead Leaker",
                "Lose 3+ games you led by 1,000+ gold at 15",
                thrown >= 3,
                f"{thrown} games",
                kind="curse",
            )
        )

    if "deaths_before_15" in ordered:
        early = float(pd.to_numeric(ordered["deaths_before_15"], errors="coerce").mean())
        out.append(
            _title(
                "ghost",
                "Early Ghost",
                "Average under 0.7 deaths before 15 minutes",
                early < 0.7,
                f"{early:.1f} per game",
                rarity="rare",
                progress=(0.7 / early) if early else 1,
            )
        )
    if "multikill_score" in ordered:
        multi = float(pd.to_numeric(ordered["multikill_score"], errors="coerce").mean())
        out.append(
            _title(
                "chain",
                "Chain Reaction",
                "Average a double kill or better per game (triples count double)",
                multi >= 1.0,
                f"{multi:.2f} per game",
                rarity="epic",
                progress=multi,
            )
        )
    if "control_wards_per_game" in ordered:
        wards = float(pd.to_numeric(ordered["control_wards_per_game"], errors="coerce").mean())
        out.append(
            _title(
                "lamplighter",
                "Lamplighter",
                "Buy 2+ control wards per game on average",
                wards >= 2,
                f"{wards:.1f} per game",
                rarity="rare",
                progress=wards / 2,
            )
        )
    if "duration_min" in ordered:
        minutes = float(pd.to_numeric(ordered["duration_min"], errors="coerce").mean())
        out.append(
            _title(
                "marathon",
                "Marathon Runner",
                "Average game length 33+ minutes",
                minutes >= 33,
                f"{minutes:.0f} min",
                kind="quirk",
                progress=minutes / 33,
            )
        )
        wins = ordered[ordered["win"] == 1]
        win_minutes = float(pd.to_numeric(wins["duration_min"], errors="coerce").mean()) if len(wins) else 0.0
        out.append(
            _title(
                "speedrun",
                "Speedrunner",
                "Your wins average under 26 minutes (5+ wins)",
                len(wins) >= 5 and 0 < win_minutes < 26,
                f"{win_minutes:.0f} min over {len(wins)} wins" if len(wins) else "no wins yet",
                rarity="rare",
                progress=min(len(wins) / 5, (26 / win_minutes) if win_minutes else 0),
            )
        )
    out.append(
        _title(
            "coinflip",
            "Coinflip Connoisseur",
            "Win rate between 48% and 52% over 20+ games",
            games >= 20 and 0.48 <= win_rate <= 0.52,
            f"{win_rate:.0%} in {games}",
            kind="quirk",
            progress=games / 20,
        )
    )
    roles = ordered["role"].value_counts() if "role" in ordered else pd.Series(dtype=int)
    if len(roles):
        main_share = float(roles.iloc[0] / games)
        out.append(
            _title(
                "one_role",
                "Role Loyalist",
                "80%+ of games in one role (10+ games)",
                games >= 10 and main_share >= 0.8,
                f"{main_share:.0%} {ROLE_PLURAL.get(str(roles.index[0]), str(roles.index[0])).rstrip('s')}",
                kind="quirk",
                progress=main_share / 0.8,
            )
        )
        played = sum(1 for r in ROLE_PLURAL if r in roles.index)
        out.append(
            _title(
                "fill",
                "Fill Enjoyer",
                "Play at least one game in all 5 roles",
                played >= 5,
                f"{played} of 5 roles",
                kind="quirk",
                progress=played / 5,
            )
        )

    deaths = float(pd.to_numeric(ordered["deaths"], errors="coerce").mean())
    out.append(
        _title(
            "respawn",
            "Frequent Respawner",
            "Average 7+ deaths per game",
            deaths >= 7,
            f"{deaths:.1f} per game",
            kind="curse",
        )
    )
    return out


RARITY_ORDER = {"legendary": 0, "epic": 1, "rare": 2, "common": 3, None: 4}
KIND_ORDER = {"skill": 0, "quirk": 1, "curse": 2}


def build(df: pd.DataFrame, benchmarks: dict[str, Any] | None, tier: str | None) -> dict[str, Any] | None:
    """Wheels for every role with enough games (main role first), the class, and the title codex."""
    if df.empty or "role" not in df:
        return None
    wheels = []
    if benchmarks is not None:
        for role, count in df["role"].value_counts().items():
            if count < MIN_ROLE_GAMES or role not in population.ROLES:
                continue
            wheel = _role_wheel(benchmarks, df, str(role), tier)
            if wheel:
                wheels.append(wheel)
    codex = titles(df, wheels[0] if wheels else None) + role_titles.titles(df)
    earned = sorted(
        (t for t in codex if t["earned"]),
        key=lambda t: (KIND_ORDER[t["kind"]], RARITY_ORDER[t["rarity"]]),
    )
    return {
        "wheels": wheels,
        "titles": codex,
        "earned": [t["key"] for t in earned],
        "benchmarks": benchmarks is not None,
        "version": PLAYSTYLE_VERSION,
    }
