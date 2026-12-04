"""LP history for Ranked Solo/Duo, worked out from rank snapshots.

Riot's API gives your current rank, LP, wins and losses, but not how much LP each game gave. So each sync stores a
snapshot, and the LP change of the games between two snapshots is:

- exact when exactly one game was played between them (the whole change belongs to that game),
- split when several were: the total change is known, and it's shared between the wins and losses,
- estimated for games before the first snapshot (or after the last): walked back from the first snapshot using
  your measured average gain and loss, or a typical +/-20 LP until there are enough exact games to measure.

Every point says which of the three it is, and the site draws estimated stretches differently.
"""

from __future__ import annotations

import math
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from lol_stat_tracker.riot_client import APEX_TIERS, DIVISIONS, RANKED_SOLO_QUEUE_ID, TIERS
from lol_stat_tracker.web.models import Match, Player, PlayerMatch, RankSnapshot, unpack, utcnow

# Used for estimates until the player has this many exact wins and losses to measure from.
TYPICAL_GAIN = 20
TYPICAL_LOSS = 20
MIN_EXACT_TO_MEASURE = 2
APEX_BASE = TIERS.index("MASTER") * 400
# A split that works out outside this range per game is not believable; spread the total evenly instead.
PLAUSIBLE = (5, 50)


def ladder_value(tier: str, division: str | None, lp: int) -> int:
    """Rank as one number: 100 per division, 400 per tier, Master and above share one scale."""
    if tier in APEX_TIERS:
        return APEX_BASE + int(lp)
    div = DIVISIONS.index(division) if division in DIVISIONS else 3
    return TIERS.index(tier) * 400 + (3 - div) * 100 + int(lp)


def rank_at(value: float, apex_tier: str | None = None) -> dict[str, Any]:
    value = max(0, round(value))
    if value >= APEX_BASE:
        return {"tier": apex_tier or "MASTER", "division": None, "lp": value - APEX_BASE}
    tier = TIERS[value // 400]
    within = value % 400
    return {"tier": tier, "division": DIVISIONS[3 - within // 100], "lp": within % 100}


def record_snapshot(session: Session, puuid: str, rank: dict[str, Any] | None) -> RankSnapshot | None:
    """Store the Solo/Duo standing from this sync if anything changed since the last one."""
    if not rank or rank.get("tier") not in TIERS:
        return None
    newest = session.scalar(
        select(Match.game_end_ms)
        .join(PlayerMatch, PlayerMatch.match_id == Match.match_id)
        .where(PlayerMatch.puuid == puuid, Match.queue_id == RANKED_SOLO_QUEUE_ID)
        .order_by(Match.game_end_ms.desc())
        .limit(1)
    )
    last = session.scalars(
        select(RankSnapshot).where(RankSnapshot.puuid == puuid).order_by(RankSnapshot.id.desc()).limit(1)
    ).first()
    same = last is not None and (
        last.tier,
        last.division,
        last.lp,
        last.wins,
        last.losses,
    ) == (
        rank["tier"],
        rank.get("division"),
        int(rank.get("lp") or 0),
        int(rank.get("wins") or 0),
        int(rank.get("losses") or 0),
    )
    if same:
        return None
    snap = RankSnapshot(
        puuid=puuid,
        taken_at=utcnow(),
        last_game_end_ms=int(newest or 0),
        tier=rank["tier"],
        division=rank.get("division"),
        lp=int(rank.get("lp") or 0),
        wins=int(rank.get("wins") or 0),
        losses=int(rank.get("losses") or 0),
    )
    session.add(snap)
    session.flush()
    return snap


def _solo_games(session: Session, puuid: str, opponents: bool = True) -> list[dict[str, Any]]:
    payload_col = Match.payload if opponents else Match.match_id
    rows = session.execute(
        select(PlayerMatch.match_id, Match.game_end_ms, PlayerMatch.features, payload_col)
        .join(Match, Match.match_id == PlayerMatch.match_id)
        .where(
            PlayerMatch.puuid == puuid,
            PlayerMatch.supported.is_(True),
            Match.queue_id == RANKED_SOLO_QUEUE_ID,
        )
        .order_by(Match.game_end_ms)
    ).all()
    games = []
    for match_id, end_ms, features, blob in rows:
        f = features or {}
        opponent = None
        opp_id = int(f.get("opponent_participant_id_used") or 0)
        if opp_id and opponents:
            for p in ((unpack(blob) or {}).get("info") or {}).get("participants", []):
                if int(p.get("participantId", 0) or 0) == opp_id:
                    opponent = p.get("championName")
                    break
        games.append(
            {
                "match_id": match_id,
                "game_end_ms": int(end_ms or 0),
                "win": bool(f.get("win")),
                "champion": f.get("champion"),
                "opponent": opponent,
                "role": f.get("role"),
                "kills": f.get("kills"),
                "deaths": f.get("deaths"),
                "assists": f.get("assists"),
                "cs": f.get("cs_total"),
                "cs_per_min": f.get("cs_per_min"),
                "kill_participation": f.get("kill_participation"),
                "vision_score": f.get("vision_score"),
            }
        )
    return games


def _split(games: list[dict[str, Any]], total: int, gain: float, loss: float) -> list[float]:
    """Share a known total LP change between games: wins and losses keep the ratio of the typical gain and loss."""
    wins = sum(g["win"] for g in games)
    losses = len(games) - wins
    if wins and not losses:
        return [total / wins] * len(games)
    if losses and not wins:
        return [total / losses] * len(games)
    ratio = gain / loss if loss else 1.0
    denominator = wins * ratio - losses
    if denominator:
        per_loss = total / denominator
        per_win = per_loss * ratio
        if PLAUSIBLE[0] <= per_win <= PLAUSIBLE[1] and PLAUSIBLE[0] <= per_loss <= PLAUSIBLE[1]:
            return [per_win if g["win"] else -per_loss for g in games]
    return [total / len(games)] * len(games)


def _whole(changes: list[float], total: int) -> list[int]:
    """Round each share to whole LP so they still add up to the known total (largest remainders get the extra)."""
    floors = [math.floor(c) for c in changes]
    extra = total - sum(floors)
    order = sorted(range(len(changes)), key=lambda i: changes[i] - floors[i], reverse=True)
    for i in order[: max(0, extra)]:
        floors[i] += 1
    return floors


def history(session: Session, puuid: str, opponents: bool = True) -> dict[str, Any]:
    """LP per Ranked Solo game. `opponents=False` skips reading each game's opponent (faster, for other pages)."""
    snaps = session.scalars(select(RankSnapshot).where(RankSnapshot.puuid == puuid).order_by(RankSnapshot.id)).all()
    games = _solo_games(session, puuid, opponents)
    player = session.get(Player, puuid)
    # The player row keeps the rank from the latest sync and is cleared when Riot says unranked.
    ranked_now = player is not None and player.tier is not None
    if not snaps:
        return {"available": False, "reason": "no_rank", "games": len(games)}

    value_of = {s.id: ladder_value(s.tier, s.division, s.lp) for s in snaps}
    changes: dict[str, tuple[float, str]] = {}  # match_id -> (lp change, exact | split)

    def between(a: RankSnapshot, b: RankSnapshot) -> list[dict[str, Any]]:
        return [g for g in games if a.last_game_end_ms < g["game_end_ms"] <= b.last_game_end_ms]

    def is_reset(a: RankSnapshot, b: RankSnapshot) -> bool:
        """A new season: the win and loss counters went back down, so the rank change isn't LP from these games."""
        return b.wins + b.losses < a.wins + a.losses

    # Between snapshots: the change is known; per game it's exact for one game, otherwise split.
    pending: list[tuple[list[dict[str, Any]], int]] = []
    for a, b in zip(snaps, snaps[1:], strict=False):
        games_ab = between(a, b)
        if not games_ab or is_reset(a, b):
            continue
        played = (b.wins + b.losses) - (a.wins + a.losses)
        total = value_of[b.id] - value_of[a.id]
        if len(games_ab) == 1 and played == 1:
            changes[games_ab[0]["match_id"]] = (float(total), "exact")
        else:
            pending.append((games_ab, total))

    exact_wins = [c for c, k in changes.values() if k == "exact" and c > 0]
    exact_losses = [-c for c, k in changes.values() if k == "exact" and c < 0]
    measured = len(exact_wins) >= MIN_EXACT_TO_MEASURE and len(exact_losses) >= MIN_EXACT_TO_MEASURE
    gain = sum(exact_wins) / len(exact_wins) if measured else TYPICAL_GAIN
    loss = sum(exact_losses) / len(exact_losses) if measured else TYPICAL_LOSS
    for games_ab, total in pending:
        for g, change in zip(games_ab, _whole(_split(games_ab, total, gain, loss), total), strict=True):
            changes[g["match_id"]] = (change, "split")

    def apex_of(snap: RankSnapshot) -> str | None:
        return snap.tier if snap.tier in APEX_TIERS else None

    def walked_back(chunk: list[dict[str, Any]], anchor: RankSnapshot) -> list[dict[str, Any]]:
        """Games before a snapshot with nothing known before them: walk back from it at the average gain and loss."""
        value = float(value_of[anchor.id])
        out = []
        for g in reversed(chunk):
            change = round(gain if g["win"] else -loss)
            out.append({**g, "lp_change": change, "kind": "estimated", "value": value, "_apex": apex_of(anchor)})
            value -= change
        return out[::-1]

    # Values: anchor every game to the snapshot after it, so known points are always where Riot said.
    first, last = snaps[0], snaps[-1]
    points = walked_back([g for g in games if g["game_end_ms"] <= first.last_game_end_ms], first)
    start_value = (points[0]["value"] - points[0]["lp_change"]) if points else float(value_of[first.id])

    for a, b in zip(snaps, snaps[1:], strict=False):
        games_ab = between(a, b)
        if not games_ab:
            continue
        if is_reset(a, b):
            # Placements and the reset itself: a new baseline, these games are estimated from it.
            points.extend(walked_back(games_ab, b))
            continue
        value = float(value_of[a.id])
        for g in games_ab:
            change, kind = changes[g["match_id"]]
            value += change
            points.append({**g, "lp_change": change, "kind": kind, "value": value, "_apex": apex_of(b) or apex_of(a)})
        # Snap to the snapshot so a dodge or decay with no game doesn't drift the line.
        points[-1]["value"] = float(value_of[b.id])

    value = float(value_of[last.id])
    for g in (g for g in games if g["game_end_ms"] > last.last_game_end_ms):
        change = round(gain if g["win"] else -loss)
        value += change
        points.append({**g, "lp_change": change, "kind": "estimated", "value": value, "_apex": apex_of(last)})

    for p in points:
        p["lp_change"] = round(p["lp_change"])
        p["value"] = max(0, round(p["value"]))
        p["rank"] = rank_at(p["value"], p.pop("_apex"))

    exact = [p for p in points if p["kind"] == "exact"]
    tracked = [p for p in points if p["kind"] != "estimated"]
    return {
        "available": True,
        # None when Riot reported no Solo/Duo rank at the latest update (unranked, or a new season's placements).
        "current": (
            {"tier": last.tier, "division": last.division, "lp": last.lp, "wins": last.wins, "losses": last.losses}
            if ranked_now
            else None
        ),
        "tracking_since": first.taken_at,
        "snapshots": len(snaps),
        "start_value": max(0, round(start_value)),
        "points": points,
        "summary": {
            "games": len(points),
            "net": round(sum(p["lp_change"] for p in points)),
            "net_tracked": round(sum(p["lp_change"] for p in tracked)) if tracked else None,
            "exact_games": len(exact),
            "split_games": sum(p["kind"] == "split" for p in points),
            "estimated_games": sum(p["kind"] == "estimated" for p in points),
            "avg_gain": round(gain, 1),
            "avg_loss": round(loss, 1),
            "measured": measured,
        },
    }


def per_match(history_payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """match_id -> {"lp": change, "estimated": bool} for games whose change came from snapshots (not walked back)."""
    if not history_payload.get("available"):
        return {}
    return {
        p["match_id"]: {"lp": p["lp_change"], "estimated": p["kind"] != "exact"}
        for p in history_payload["points"]
        if p["kind"] != "estimated"
    }
