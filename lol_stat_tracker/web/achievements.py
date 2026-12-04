"""Achievements: feats done in a single game, collected as badges and kept for good.

Each one is a rule on one participant's line in Riot's match data (no timeline needed), so the same check runs on
every player in every game the site has stored. That gives each achievement a real rarity: how often it happened
across all player-games on this site, and how many tracked players have unlocked it. Difficulty comes from that
measured rarity once enough games are counted; until then the design estimate is shown and marked as such.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from lol_stat_tracker.features import _game_duration_seconds, is_supported_match
from lol_stat_tracker.web.models import AchievementStat, Match, PlayerAchievement, PlayerMatch, unpack

# A measured rarity needs this many player-games before it replaces the design estimate.
MIN_GAMES_FOR_RARITY = 300
TOTAL_KEY = "__games__"
# Difficulty from how often it happens per game.
DIFFICULTY = [(0.005, "mythic"), (0.02, "legendary"), (0.08, "epic"), (0.25, "rare"), (1.01, "common")]


@dataclass(frozen=True)
class Achievement:
    key: str
    name: str
    text: str
    category: str  # combat | carry | team | vision | objectives | farming | survival | wild
    estimate: str  # design difficulty until measured
    check: Callable[[dict[str, Any], dict[str, Any]], bool]


def _c(p: dict[str, Any], key: str) -> float:
    """A number from Riot's 'challenges' block (0 when Riot didn't send it)."""
    try:
        return float((p.get("challenges") or {}).get(key) or 0)
    except (TypeError, ValueError):
        return 0.0


def _n(p: dict[str, Any], key: str) -> float:
    try:
        return float(p.get(key) or 0)
    except (TypeError, ValueError):
        return 0.0


def _minutes(ctx: dict[str, Any]) -> float:
    return max(ctx["minutes"], 1.0)


def _takedowns(p: dict[str, Any]) -> float:
    return _n(p, "kills") + _n(p, "assists")


ACHIEVEMENTS: list[Achievement] = [
    # Combat
    Achievement(
        "penta", "Five Alarm Fire", "Get a pentakill.", "combat", "mythic", lambda p, c: _n(p, "pentaKills") >= 1
    ),
    Achievement(
        "quadra",
        "Four Course Meal",
        "Get a quadra kill.",
        "combat",
        "legendary",
        lambda p, c: _n(p, "quadraKills") >= 1,
    ),
    Achievement("triple", "Hat Trick", "Get a triple kill.", "combat", "epic", lambda p, c: _n(p, "tripleKills") >= 1),
    Achievement(
        "spree8",
        "Unstoppable Force",
        "Kill 8 enemies without dying in between.",
        "combat",
        "epic",
        lambda p, c: _n(p, "largestKillingSpree") >= 8,
    ),
    Achievement(
        "solo3",
        "Duel Night",
        "Win 3 one-on-one fights (solo kills) in one game.",
        "combat",
        "rare",
        lambda p, c: _c(p, "soloKills") >= 3,
    ),
    Achievement(
        "solo6",
        "One-Person Army",
        "Get 6 solo kills in one game.",
        "combat",
        "legendary",
        lambda p, c: _c(p, "soloKills") >= 6,
    ),
    Achievement(
        "first_blood", "Opening Act", "Draw first blood.", "combat", "rare", lambda p, c: bool(p.get("firstBloodKill"))
    ),
    Achievement(
        "outnumbered",
        "Outnumbered, Not Outplayed",
        "Get 2 kills while the enemy had more champions in the fight.",
        "combat",
        "rare",
        lambda p, c: _c(p, "outnumberedKills") >= 2,
    ),
    Achievement(
        "one_spell",
        "One Button Wonder",
        "Kill 2+ champions with a single ability.",
        "combat",
        "epic",
        lambda p, c: _c(p, "multiKillOneSpell") >= 1,
    ),
    Achievement(
        "home_defense",
        "Home Defense",
        "Get 2 kills under your own tower.",
        "combat",
        "rare",
        lambda p, c: _c(p, "killsUnderOwnTurret") >= 2,
    ),
    # Carrying
    Achievement(
        "deathless",
        "Not a Scratch",
        "Win without dying, with 10+ takedowns.",
        "carry",
        "epic",
        lambda p, c: bool(p.get("win")) and _n(p, "deaths") == 0 and _takedowns(p) >= 10,
    ),
    Achievement(
        "kda10",
        "Statistically Unfair",
        "Finish with a KDA of 10 or more (at least 10 takedowns).",
        "carry",
        "epic",
        lambda p, c: _takedowns(p) >= 10 and _takedowns(p) / max(_n(p, "deaths"), 1) >= 10,
    ),
    Achievement(
        "dmg40",
        "The Whole Team",
        "Deal 40%+ of your team's damage to champions.",
        "carry",
        "epic",
        lambda p, c: _c(p, "teamDamagePercentage") >= 0.4,
    ),
    Achievement(
        "kp80",
        "Main Character",
        "Take part in 80%+ of your team's kills (10+ team kills).",
        "carry",
        "rare",
        lambda p, c: _c(p, "killParticipation") >= 0.8 and c["team_kills"] >= 10,
    ),
    Achievement(
        "gold20k",
        "Fort Knox",
        "Earn 20,000 gold in one game.",
        "carry",
        "rare",
        lambda p, c: _n(p, "goldEarned") >= 20000,
    ),
    Achievement(
        "speedrun",
        "Speedrun",
        "Win in under 20 minutes.",
        "carry",
        "rare",
        lambda p, c: bool(p.get("win")) and c["minutes"] < 20,
    ),
    # Team play
    Achievement(
        "medic",
        "Field Medic",
        "Heal teammates for 8,000+.",
        "team",
        "rare",
        lambda p, c: _n(p, "totalHealsOnTeammates") >= 8000,
    ),
    Achievement(
        "guardian",
        "Guardian Angel",
        "Save 2 allies from death.",
        "team",
        "epic",
        lambda p, c: _c(p, "saveAllyFromDeath") >= 2,
    ),
    Achievement(
        "cc60",
        "Stop Right There",
        "Crowd control enemies for 60+ seconds.",
        "team",
        "rare",
        lambda p, c: _n(p, "timeCCingOthers") >= 60,
    ),
    Achievement(
        "shield",
        "Human Shield",
        "Take 35%+ of the damage your team took.",
        "team",
        "rare",
        lambda p, c: _c(p, "damageTakenOnTeamPercentage") >= 0.35,
    ),
    Achievement(
        "early_ace",
        "Early Wipe",
        "Your team aces the enemy before 15 minutes.",
        "team",
        "epic",
        lambda p, c: _c(p, "acesBefore15Minutes") >= 1,
    ),
    Achievement(
        "flawless_ace",
        "Clean Sweep",
        "Your team aces the enemy without losing anyone.",
        "team",
        "rare",
        lambda p, c: _c(p, "flawlessAces") >= 1,
    ),
    Achievement(
        "ambush",
        "Ambush Squad",
        "Get 5 pick kills with an ally.",
        "team",
        "rare",
        lambda p, c: _c(p, "pickKillWithAlly") >= 5,
    ),
    # Vision
    Achievement(
        "vision3",
        "All-Seeing Eye",
        "Get 3+ vision score per minute.",
        "vision",
        "epic",
        lambda p, c: _n(p, "visionScore") / _minutes(c) >= 3,
    ),
    Achievement(
        "ward_hunter",
        "Lights Out Crew",
        "Destroy 10 enemy wards.",
        "vision",
        "rare",
        lambda p, c: _n(p, "wardsKilled") >= 10,
    ),
    Achievement(
        "control_freak",
        "Control Freak",
        "Place 5 control wards.",
        "vision",
        "rare",
        lambda p, c: _c(p, "controlWardsPlaced") >= 5,
    ),
    Achievement(
        "ninja",
        "Ninja Recall",
        "Recall 3 times without the enemy seeing you.",
        "vision",
        "rare",
        lambda p, c: _c(p, "unseenRecalls") >= 3,
    ),
    # Objectives
    Achievement(
        "steal",
        "Grand Theft Dragon",
        "Steal an epic monster (dragon, baron, herald).",
        "objectives",
        "epic",
        lambda p, c: _c(p, "epicMonsterSteals") >= 1,
    ),
    Achievement(
        "solo_baron",
        "Baron Solo Artist",
        "Kill Baron Nashor alone.",
        "objectives",
        "mythic",
        lambda p, c: _c(p, "soloBaronKills") >= 1,
    ),
    Achievement(
        "dragons3",
        "Dragon Hoarder",
        "Land the killing blow on 3 dragons.",
        "objectives",
        "epic",
        lambda p, c: _n(p, "dragonKills") >= 3,
    ),
    Achievement(
        "towers4",
        "Demolition Crew",
        "Destroy 4 towers yourself.",
        "objectives",
        "epic",
        lambda p, c: _n(p, "turretKills") >= 4,
    ),
    Achievement(
        "plates5",
        "Plate Collector",
        "Take 5 tower plates.",
        "objectives",
        "rare",
        lambda p, c: _n(p, "turretPlatesTaken") >= 5,
    ),
    Achievement(
        "buff_burglar",
        "Buff Burglar",
        "Steal 2 enemy jungle buffs.",
        "objectives",
        "rare",
        lambda p, c: _c(p, "buffsStolen") >= 2,
    ),
    # Farming
    Achievement(
        "cs10",
        "Minion Massacre",
        "Average 10+ CS per minute (20+ minute game).",
        "farming",
        "epic",
        lambda p, c: (
            c["minutes"] >= 20 and (_n(p, "totalMinionsKilled") + _n(p, "neutralMinionsKilled")) / _minutes(c) >= 10
        ),
    ),
    Achievement(
        "lane_cs80",
        "Perfect Ten",
        "Last-hit 80+ lane minions in the first 10 minutes.",
        "farming",
        "epic",
        lambda p, c: _c(p, "laneMinionsFirst10Minutes") >= 80,
    ),
    Achievement(
        "cs_gap",
        "Starve Them Out",
        "Get 50+ CS ahead of your lane opponent.",
        "farming",
        "rare",
        lambda p, c: _c(p, "maxCsAdvantageOnLaneOpponent") >= 50,
    ),
    Achievement(
        "level_gap",
        "Level Gap",
        "Get 3 levels ahead of your lane opponent.",
        "farming",
        "rare",
        lambda p, c: _c(p, "maxLevelLeadLaneOpponent") >= 3,
    ),
    # Survival
    Achievement(
        "one_hp",
        "One HP Wonder",
        "Survive with single-digit health.",
        "survival",
        "rare",
        lambda p, c: _c(p, "survivedSingleDigitHpCount") >= 1,
    ),
    Achievement(
        "matrix",
        "Matrix Mode",
        "Dodge 60 skillshots.",
        "survival",
        "rare",
        lambda p, c: _c(p, "skillshotsDodged") >= 60,
    ),
    Achievement(
        "marathon", "Marathon", "Play a game that lasts 45+ minutes.", "wild", "rare", lambda p, c: c["minutes"] >= 45
    ),
    # Infamous (still collectible)
    Achievement(
        "respawn15",
        "Respawn Timer Expert",
        "Die 15+ times in one game. It happens.",
        "wild",
        "rare",
        lambda p, c: _n(p, "deaths") >= 15,
    ),
    Achievement(
        "pacifist",
        "Pacifist Run",
        "Finish a 20+ minute game with 0 kills and 0 assists.",
        "wild",
        "rare",
        lambda p, c: c["minutes"] >= 20 and _takedowns(p) == 0,
    ),
]
BY_KEY = {a.key: a for a in ACHIEVEMENTS}


def earned_in(payload: dict[str, Any], participant: dict[str, Any]) -> list[str]:
    """Achievement keys this participant earned in this game."""
    info = payload.get("info") or {}
    team = participant.get("teamId")
    ctx = {
        "minutes": _game_duration_seconds(info) / 60.0,
        "team_kills": sum(_n(p, "kills") for p in info.get("participants", []) if p.get("teamId") == team),
    }
    out = []
    for a in ACHIEVEMENTS:
        try:
            if a.check(participant, ctx):
                out.append(a.key)
        except (TypeError, ValueError, ZeroDivisionError):
            continue
    return out


def for_player(payload: dict[str, Any], puuid: str) -> list[str] | None:
    """Keys a player earned in a game, or None for games that don't count (remakes, other modes)."""
    if not is_supported_match(payload):
        return None
    me = next((p for p in (payload.get("info") or {}).get("participants", []) if p.get("puuid") == puuid), None)
    return earned_in(payload, me) if me else None


# ---------------------------------------------------------------------------
# Site-wide rarity
# ---------------------------------------------------------------------------


def count_match(session: Session, match: Match) -> None:
    """Add every participant of a stored game to the site-wide counts, once per game."""
    if match.achievements_counted:
        return
    match.achievements_counted = True
    payload = unpack(match.payload) or {}
    if not is_supported_match(payload):
        return
    totals: dict[str, int] = {TOTAL_KEY: 0}
    for p in (payload.get("info") or {}).get("participants", []):
        totals[TOTAL_KEY] += 1
        for key in earned_in(payload, p):
            totals[key] = totals.get(key, 0) + 1
    for key, n in totals.items():
        row = session.get(AchievementStat, key)
        if row is None:
            session.add(AchievementStat(key=key, games=n))
        else:
            row.games += n
    session.flush()


def count_pending(session: Session, limit: int = 25) -> int:
    """Count games stored before achievements existed, a few at a time. Returns games processed."""
    matches = session.scalars(select(Match).where(Match.achievements_counted.is_(False)).limit(limit)).all()
    for match in matches:
        count_match(session, match)
    return len(matches)


def reset_counts(session: Session) -> None:
    """Start the site-wide counts over (for when an achievement's rule changes)."""
    session.execute(update(Match).values(achievements_counted=False))
    for row in session.scalars(select(AchievementStat)).all():
        session.delete(row)


# ---------------------------------------------------------------------------
# Per player
# ---------------------------------------------------------------------------


def rebuild_player(session: Session, puuid: str) -> None:
    """Recompute a player's badge collection from every stored game of theirs (kept even after games age out)."""
    links = session.scalars(select(PlayerMatch).where(PlayerMatch.puuid == puuid)).all()
    found: dict[str, dict[str, Any]] = {}
    for link in links:
        keys = link.achievements
        if keys is None:
            match = session.get(Match, link.match_id)
            keys = for_player(unpack(match.payload) or {}, puuid) if match else None
            link.achievements = keys or []
        for key in keys or []:
            entry = found.setdefault(key, {"count": 0, "first": None, "last": None})
            entry["count"] += 1
            when = (int(link.game_end_ms or 0), link.match_id)
            entry["first"] = min(entry["first"], when) if entry["first"] else when
            entry["last"] = max(entry["last"], when) if entry["last"] else when
    existing = {r.key: r for r in session.scalars(select(PlayerAchievement).where(PlayerAchievement.puuid == puuid))}
    for key, entry in found.items():
        row = existing.get(key) or PlayerAchievement(puuid=puuid, key=key)
        if key not in existing:
            session.add(row)
        row.count = entry["count"]
        row.first_end_ms, row.first_match_id = entry["first"]
        row.last_end_ms, row.last_match_id = entry["last"]
    # Never drop a badge: a game that aged out of Riot's history still happened.
    session.flush()


def ensure_player(session: Session, puuid: str) -> None:
    """Check games synced before achievements existed, so a player sees their badges without pressing Update."""
    # Checked in Python: a JSON column can hold SQL NULL or JSON null, and both read back as None.
    checked = session.scalars(select(PlayerMatch.achievements).where(PlayerMatch.puuid == puuid)).all()
    if any(keys is None for keys in checked):
        rebuild_player(session, puuid)


ESTIMATE_ORDER = {name: i for i, (_, name) in enumerate(DIFFICULTY)}


def rarest_first(session: Session, keys: list[str]) -> list[str]:
    """Known keys ordered rarest first: by measured rate once there's enough data, else by the design estimate."""
    keys = [k for k in keys if k in BY_KEY]
    if len(keys) < 2:
        return keys
    stats = {r.key: r.games for r in session.scalars(select(AchievementStat))}
    total = stats.get(TOTAL_KEY, 0)
    if total >= MIN_GAMES_FOR_RARITY:
        return sorted(keys, key=lambda k: stats.get(k, 0) / total)
    return sorted(keys, key=lambda k: ESTIMATE_ORDER[BY_KEY[k].estimate])


def _difficulty(rate: float | None, estimate: str) -> tuple[str, bool]:
    if rate is None:
        return estimate, False
    return next(name for limit, name in DIFFICULTY if rate < limit), True


def collection(session: Session, puuid: str) -> dict[str, Any]:
    """Every achievement with the player's progress and the site-wide rarity."""
    stats = {r.key: r.games for r in session.scalars(select(AchievementStat))}
    total_games = stats.get(TOTAL_KEY, 0)
    measured = total_games >= MIN_GAMES_FOR_RARITY
    tracked_players = int(session.scalar(select(func.count(func.distinct(PlayerMatch.puuid)))) or 0)
    holders = dict(session.execute(select(PlayerAchievement.key, func.count()).group_by(PlayerAchievement.key)).all())
    mine = {r.key: r for r in session.scalars(select(PlayerAchievement).where(PlayerAchievement.puuid == puuid))}
    items = []
    for a in ACHIEVEMENTS:
        rate = (stats.get(a.key, 0) / total_games) if measured else None
        difficulty, from_data = _difficulty(rate, a.estimate)
        row = mine.get(a.key)
        items.append(
            {
                "key": a.key,
                "name": a.name,
                "text": a.text,
                "category": a.category,
                "difficulty": difficulty,
                "difficulty_measured": from_data,
                "game_rate": rate,
                "players_rate": (holders.get(a.key, 0) / tracked_players) if tracked_players else None,
                "earned": row is not None,
                "count": row.count if row else 0,
                "first_match_id": row.first_match_id if row else None,
                "first_end_ms": row.first_end_ms if row else None,
                "last_end_ms": row.last_end_ms if row else None,
            }
        )
    return {
        "achievements": items,
        "earned": sum(i["earned"] for i in items),
        "total": len(items),
        "site_games": total_games,
        "tracked_players": tracked_players,
        "measured": measured,
        "min_games_for_rarity": MIN_GAMES_FOR_RARITY,
    }
