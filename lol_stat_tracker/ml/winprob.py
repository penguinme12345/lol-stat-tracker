"""Minute-by-minute win probability from game state, trained on every cached game's timeline.

The state is always described from one team's side as differences (gold, XP, kills, towers, objectives) plus the
game clock. Each training frame is added from both teams' sides with the label flipped, and predictions average the
two views, so P(blue wins) + P(red wins) is exactly 1. Monotonic constraints keep the model sensible on little data:
more gold, kills or objectives never lowers your win chance.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from lol_stat_tracker.ml.evaluation import bootstrap_metrics, calibration_bins, expected_calibration_error

MODEL_NAME = "win_probability"
# Bump when STATE_COLUMNS or how they're computed changes; older stored models are then ignored.
STATE_VERSION = 1
# Below this many games the curve isn't shown: there isn't enough data to trust it.
MIN_GAMES = 150

STATE_COLUMNS = [
    "minute",
    "gold_diff_k",
    "xp_diff_k",
    "kill_diff",
    "tower_diff",
    "inhib_diff",
    "dragon_diff",
    "elder_diff",
    "baron_diff",
    "herald_diff",
    "grub_diff",
]
DIFF_COLUMNS = STATE_COLUMNS[1:]
# +1: more of it can only help the team it's counted for. 0 for the clock.
MONOTONIC = [0] + [1] * len(DIFF_COLUMNS)

# Rough team gold an event hands over, used only when estimating one event's effect in isolation.
EVENT_GOLD = {"kill": 300, "tower": 550, "inhibitor": 50, "baron": 1500, "dragon": 0, "elder": 0, "herald": 0}

_MONSTER_COLUMN = {
    "BARON_NASHOR": "baron_diff",
    "RIFTHERALD": "herald_diff",
    "HORDE": "grub_diff",
    "DRAGON": "dragon_diff",
}


# ---------------------------------------------------------------------------
# Game state from a timeline
# ---------------------------------------------------------------------------


@dataclass
class TeamEvent:
    """A state-changing event, credited to the team that benefits from it."""

    t_ms: int
    column: str
    team: int  # 100 or 200
    kind: str
    killer: int | None = None
    victim: int | None = None
    assists: tuple[int, ...] = ()


def team_lookup(participants: list[dict[str, Any]]) -> dict[int, int]:
    return {int(p.get("participantId", 0)): int(p.get("teamId", 0)) for p in participants}


def winning_team(match_payload: dict[str, Any]) -> int | None:
    info = match_payload.get("info", {})
    for team in info.get("teams", []):
        if team.get("win") is True:
            return int(team.get("teamId", 0))
    for p in info.get("participants", []):
        if p.get("win") is True:
            return int(p.get("teamId", 0))
    return None


def team_events(timeline: dict[str, Any], team_of: dict[int, int]) -> list[TeamEvent]:
    events: list[TeamEvent] = []
    for frame in timeline.get("info", {}).get("frames", []):
        for ev in frame.get("events", []):
            kind = ev.get("type")
            t = int(ev.get("timestamp", 0))
            if kind == "CHAMPION_KILL":
                killer = int(ev.get("killerId", 0) or 0)
                victim = int(ev.get("victimId", 0) or 0)
                victim_team = team_of.get(victim)
                if victim_team is None:
                    continue
                events.append(
                    TeamEvent(
                        t,
                        "kill_diff",
                        300 - victim_team,  # credited to the other team, even for executions
                        "kill",
                        killer=killer or None,
                        victim=victim,
                        assists=tuple(int(a) for a in ev.get("assistingParticipantIds") or []),
                    )
                )
            elif kind == "BUILDING_KILL":
                lost_by = int(ev.get("teamId", 0))
                if lost_by not in (100, 200):
                    continue
                building = ev.get("buildingType")
                if building == "TOWER_BUILDING":
                    events.append(TeamEvent(t, "tower_diff", 300 - lost_by, "tower"))
                elif building == "INHIBITOR_BUILDING":
                    events.append(TeamEvent(t, "inhib_diff", 300 - lost_by, "inhibitor"))
            elif kind == "ELITE_MONSTER_KILL":
                team = int(ev.get("killerTeamId", 0))
                if team not in (100, 200):
                    continue
                monster = ev.get("monsterType")
                if monster == "DRAGON" and ev.get("monsterSubType") == "ELDER_DRAGON":
                    events.append(TeamEvent(t, "elder_diff", team, "elder"))
                elif monster in _MONSTER_COLUMN:
                    kind_name = {"BARON_NASHOR": "baron", "RIFTHERALD": "herald", "HORDE": "grubs"}.get(
                        monster, "dragon"
                    )
                    events.append(TeamEvent(t, _MONSTER_COLUMN[monster], team, kind_name))
    events.sort(key=lambda e: e.t_ms)
    return events


class GameState:
    """Answers 'what was the state at time t' for one game, from team 100's side."""

    def __init__(self, timeline: dict[str, Any], participants: list[dict[str, Any]]) -> None:
        self.team_of = team_lookup(participants)
        frames = timeline.get("info", {}).get("frames", [])
        self.frame_ms: list[int] = []
        self.gold_diff: list[float] = []
        self.xp_diff: list[float] = []
        for frame in frames:
            gold = xp = 0.0
            for pid, pf in (frame.get("participantFrames") or {}).items():
                sign = 1.0 if self.team_of.get(int(pid)) == 100 else -1.0
                gold += sign * float(pf.get("totalGold", 0))
                xp += sign * float(pf.get("xp", 0))
            self.frame_ms.append(int(frame.get("timestamp", 0)))
            self.gold_diff.append(gold)
            self.xp_diff.append(xp)
        self.events = team_events(timeline, self.team_of)
        self._event_ms = [e.t_ms for e in self.events]

    @property
    def duration_ms(self) -> int:
        return self.frame_ms[-1] if self.frame_ms else 0

    def _interp(self, values: list[float], t_ms: int) -> float:
        if not values:
            return 0.0
        return float(np.interp(t_ms, self.frame_ms, values))

    def state(self, t_ms: int, inclusive: bool = True) -> dict[str, float]:
        """State for team 100 at t. With inclusive=False, events at exactly t are not yet counted."""
        counts = dict.fromkeys(DIFF_COLUMNS[2:], 0.0)
        end = bisect.bisect_right(self._event_ms, t_ms) if inclusive else bisect.bisect_left(self._event_ms, t_ms)
        for ev in self.events[:end]:
            counts[ev.column] += 1.0 if ev.team == 100 else -1.0
        return {
            "minute": t_ms / 60_000,
            "gold_diff_k": self._interp(self.gold_diff, t_ms) / 1000,
            "xp_diff_k": self._interp(self.xp_diff, t_ms) / 1000,
            **counts,
        }


def mirror(state: dict[str, float]) -> dict[str, float]:
    return {k: (v if k == "minute" else -v) for k, v in state.items()}


def training_rows(games: Iterable[tuple[str, dict[str, Any], dict[str, Any]]]) -> pd.DataFrame:
    """(match_id, match payload, timeline) -> one row per minute per team side, labeled with that side's result."""
    rows: list[dict[str, Any]] = []
    for match_id, payload, timeline in games:
        winner = winning_team(payload)
        if winner not in (100, 200):
            continue
        game = GameState(timeline, payload.get("info", {}).get("participants", []))
        for t_ms in game.frame_ms[1:]:
            blue = game.state(t_ms)
            blue_won = int(winner == 100)
            rows.append({**blue, "win": blue_won, "match_id": match_id, "side": 100})
            rows.append({**mirror(blue), "win": 1 - blue_won, "match_id": match_id, "side": 200})
    return pd.DataFrame(rows, columns=[*STATE_COLUMNS, "win", "match_id", "side"])


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class WinProbabilityModel:
    """Wraps a classifier so predictions are symmetric between the two teams."""

    def __init__(self, estimator: Any, kind: str) -> None:
        self.estimator = estimator
        self.kind = kind

    def fit(self, frame: pd.DataFrame) -> WinProbabilityModel:
        self.estimator.fit(frame[self.columns].to_numpy(dtype=float), frame["win"].to_numpy(dtype=int))
        return self

    @property
    def columns(self) -> list[str]:
        return STATE_COLUMNS if self.kind == "boosted" else ["gold_diff_k"]

    def predict(self, states: pd.DataFrame | list[dict[str, float]]) -> np.ndarray:
        frame = pd.DataFrame(states, columns=STATE_COLUMNS) if isinstance(states, list) else states
        x = frame[STATE_COLUMNS].to_numpy(dtype=float)
        mirrored = x.copy()
        mirrored[:, 1:] *= -1
        idx = [STATE_COLUMNS.index(c) for c in self.columns]
        p = self.estimator.predict_proba(x[:, idx])[:, 1]
        q = self.estimator.predict_proba(mirrored[:, idx])[:, 1]
        return (p + (1 - q)) / 2


def make_boosted() -> WinProbabilityModel:
    return WinProbabilityModel(
        HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            monotonic_cst=MONOTONIC,
            random_state=0,
        ),
        kind="boosted",
    )


def make_gold_baseline() -> WinProbabilityModel:
    return WinProbabilityModel(LogisticRegression(max_iter=1000), kind="gold_only")


def evaluate_and_fit(frame: pd.DataFrame, n_splits: int = 5) -> tuple[WinProbabilityModel, dict[str, Any]]:
    """Cross-validate by game (frames from one game never straddle train and test), then fit on everything.

    The boosted model is only used if it beats the gold-only baseline on held-out Brier score; otherwise the baseline
    is what gets stored, and the metrics say so.
    """
    games = frame["match_id"].nunique()
    n_splits = max(2, min(n_splits, games))
    blue = (frame["side"] == 100).to_numpy()
    folds = list(GroupKFold(n_splits=n_splits).split(frame, groups=frame["match_id"]))
    predictions = {"boosted": np.zeros(len(frame)), "gold_only": np.zeros(len(frame))}
    for train_idx, test_idx in folds:
        train, test = frame.iloc[train_idx], frame.iloc[test_idx]
        for name, factory in (("boosted", make_boosted), ("gold_only", make_gold_baseline)):
            predictions[name][test_idx] = factory().fit(train).predict(test)

    # Score blue-side rows only: the red rows are the same frames mirrored and would double-count.
    y = frame["win"].to_numpy(dtype=int)[blue]
    scored = {name: bootstrap_metrics(y, p[blue], n_boot=200) for name, p in predictions.items()}
    winner = "boosted" if scored["boosted"]["brier"].value < scored["gold_only"]["brier"].value else "gold_only"

    late = frame["minute"].to_numpy()[blue] >= 15
    metrics = {
        "state_version": STATE_VERSION,
        "games": int(games),
        "frames": int(blue.sum()),
        "method": f"{n_splits}-fold cross-validation grouped by game",
        "model": winner,
        "metrics": {k: v.as_dict() for k, v in scored[winner].items()},
        "baseline": {k: v.as_dict() for k, v in scored["gold_only"].items()},
        "calibration": calibration_bins(y, predictions[winner][blue], n_bins=10),
        "calibration_error": expected_calibration_error(y, predictions[winner][blue], n_bins=10),
        "late_game_auc": bootstrap_metrics(y[late], predictions[winner][blue][late], n_boot=100)["roc_auc"].as_dict()
        if late.sum() > 20
        else None,
    }
    model = (make_boosted if winner == "boosted" else make_gold_baseline)().fit(frame)
    return model, metrics


# ---------------------------------------------------------------------------
# Using the model on one game
# ---------------------------------------------------------------------------


def _from_side(state: dict[str, float], team_id: int) -> dict[str, float]:
    return state if team_id == 100 else mirror(state)


def _event_label(ev: TeamEvent, team_id: int, participant_id: int) -> tuple[str, str] | None:
    """(who, text) for events worth showing; None for other players' kills."""
    ours = ev.team == team_id
    if ev.kind == "kill":
        if ev.victim == participant_id:
            return "you", "You died"
        if ev.killer == participant_id:
            return "you", "You got a kill"
        if participant_id in ev.assists:
            return "you", "You assisted a kill"
        return None
    names = {
        "tower": "a tower",
        "inhibitor": "an inhibitor",
        "dragon": "a dragon",
        "elder": "Elder Dragon",
        "baron": "Baron",
        "herald": "Rift Herald",
        "grubs": "Void Grubs",
    }
    if ev.kind == "grubs":
        return "team", "Your team killed a Void Grub" if ours else "The enemy killed a Void Grub"
    return "team", f"Your team took {names[ev.kind]}" if ours else f"The enemy took {names[ev.kind]}"


def game_curve(
    model: WinProbabilityModel,
    timeline: dict[str, Any],
    participants: list[dict[str, Any]],
    team_id: int,
    participant_id: int,
    max_moments: int = 5,
) -> dict[str, Any]:
    """Win chance each minute for `team_id`, and the events that moved it most."""
    game = GameState(timeline, participants)
    if not game.frame_ms:
        return {"series": [], "moments": []}
    minutes = game.frame_ms
    probs = model.predict([_from_side(game.state(t), team_id) for t in minutes])
    series = [
        {"minute": round(t / 60_000, 1), "win_prob": round(float(p), 4)} for t, p in zip(minutes, probs, strict=True)
    ]

    # One event's effect: the state just before it vs. the same state with only that event (and its gold) added.
    candidates = []
    for ev in game.events:
        label = _event_label(ev, team_id, participant_id)
        if label is None or ev.kind == "grubs":
            continue
        before = game.state(ev.t_ms, inclusive=False)
        after = dict(before)
        sign = 1.0 if ev.team == 100 else -1.0
        after[ev.column] += sign
        after["gold_diff_k"] += sign * EVENT_GOLD.get(ev.kind, 0) / 1000
        candidates.append((ev, label, _from_side(before, team_id), _from_side(after, team_id)))
    moments = []
    if candidates:
        p_before = model.predict([c[2] for c in candidates])
        p_after = model.predict([c[3] for c in candidates])
        for (ev, (who, text), *_), pb, pa in zip(candidates, p_before, p_after, strict=True):
            moments.append(
                {
                    "minute": round(ev.t_ms / 60_000, 2),
                    "type": ev.kind,
                    "who": who,
                    "text": text,
                    "win_prob_before": round(float(pb), 4),
                    "impact": round(float(pa - pb), 4),
                }
            )
    top = sorted(moments, key=lambda m: abs(m["impact"]), reverse=True)[:max_moments]
    top.sort(key=lambda m: m["minute"])
    yours = [m for m in moments if m["who"] == "you"]
    return {
        "series": series,
        "moments": top,
        "your_events_total_impact": round(sum(m["impact"] for m in yours), 4) if yours else None,
    }


# ---------------------------------------------------------------------------
# Turning points: the stretches of a game that cost (or won) the most win chance
# ---------------------------------------------------------------------------

# Events closer together than this are one fight or one play (a pick, then the Baron it opened up).
PLAY_GAP_MS = 30_000
# A play never runs longer than this, so a long skirmish late in the game doesn't swallow everything after it.
PLAY_MAX_MS = 90_000


def respawn_ms(death_ms: int) -> int:
    """Rough death timer at a game time: about 8s early on, growing to about a minute late (level and the
    late-game timer both scale with the clock). Used to tell whether the player was still dead when a play began."""
    return int(min(60_000, 6_000 + 0.0365 * death_ms))


# Plays that moved the win chance less than this aren't worth explaining.
MIN_SWING = 0.03
# Two or more enemies and no teammate in the fight within this window: caught alone.
ALONE_WINDOW_MS = 10_000

_OBJECTIVE_NAMES = {
    "tower": ("a tower", "towers"),
    "inhibitor": ("an inhibitor", "inhibitors"),
    "dragon": ("a dragon", "dragons"),
    "elder": ("Elder Dragon", "Elder Dragon"),
    "baron": ("Baron", "Baron"),
    "herald": ("Rift Herald", "Rift Herald"),
    "grubs": ("a Void Grub", "Void Grubs"),
}
_OBJECTIVE_ORDER = ["elder", "baron", "inhibitor", "dragon", "herald", "tower", "grubs"]


def _objective_list(kinds: list[str]) -> str:
    counts: dict[str, int] = {}
    for k in kinds:
        counts[k] = counts.get(k, 0) + 1
    parts = []
    for k in _OBJECTIVE_ORDER:
        n = counts.get(k)
        if not n:
            continue
        one, many = _OBJECTIVE_NAMES[k]
        parts.append(one if n == 1 else (many if k in ("elder", "baron", "herald") else f"{n} {many}"))
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _plays(events: list[TeamEvent]) -> list[list[TeamEvent]]:
    plays: list[list[TeamEvent]] = []
    for ev in events:
        if plays and ev.t_ms - plays[-1][-1].t_ms <= PLAY_GAP_MS and ev.t_ms - plays[-1][0].t_ms <= PLAY_MAX_MS:
            plays[-1].append(ev)
        else:
            plays.append([ev])
    return plays


def _apply(state: dict[str, float], events: Iterable[TeamEvent]) -> dict[str, float]:
    out = dict(state)
    for ev in events:
        sign = 1.0 if ev.team == 100 else -1.0
        out[ev.column] += sign
        out["gold_diff_k"] += sign * EVENT_GOLD.get(ev.kind, 0) / 1000
    return out


def _caught_alone(death: TeamEvent, kills: list[TeamEvent], allies: set[int]) -> bool:
    enemies = {death.killer, *death.assists} - {None, 0}
    if len(enemies) < 2:
        return False
    for other in kills:
        if other is death or abs(other.t_ms - death.t_ms) > ALONE_WINDOW_MS:
            continue
        if {other.killer, other.victim, *other.assists} & allies:
            return False
    return True


def _describe_play(play: list[TeamEvent], team_id: int, you_died: bool, died_before: bool) -> tuple[str, str]:
    """(title, detail) in plain words: what happened in this stretch."""
    ours = sum(1 for e in play if e.kind == "kill" and e.team == team_id)
    theirs = sum(1 for e in play if e.kind == "kill" and e.team != team_id)
    ours_obj = [e.kind for e in play if e.kind != "kill" and e.team == team_id]
    their_obj = [e.kind for e in play if e.kind != "kill" and e.team != team_id]

    parts = []
    if ours and theirs:
        if ours == theirs:
            parts.append(f"Traded kills {ours}-for-{theirs}")
        else:
            parts.append(f"{'Lost' if theirs > ours else 'Won'} a {ours}-for-{theirs} fight")
    elif theirs == 1:
        parts.append("You were picked off" if you_died else "A teammate was picked off")
    elif theirs:
        parts.append(f"Your team lost {theirs} without a kill back")
    elif ours == 1:
        parts.append("Your team got a pick")
    elif ours:
        parts.append(f"Your team got {ours} kills without losing anyone")
    if their_obj:
        parts.append(
            f"the enemy took {_objective_list(their_obj)}" if parts else f"The enemy took {_objective_list(their_obj)}"
        )
    if ours_obj:
        parts.append(
            f"your team took {_objective_list(ours_obj)}" if parts else f"Your team took {_objective_list(ours_obj)}"
        )
    title = ", then ".join(parts) if parts else "A quiet trade"

    detail = "You were dead when it started." if died_before else "You died in it." if you_died else ""
    return title, detail


def turning_points(
    model: WinProbabilityModel,
    timeline: dict[str, Any],
    participants: list[dict[str, Any]],
    team_id: int,
    participant_id: int,
    game: GameState | None = None,
) -> dict[str, Any]:
    """The plays (a fight plus what it led to) that moved the win chance most, and whose they were.

    Each play's swing is the model's win chance with the whole play applied vs. just before it. `your_part` is the
    swing from the player's own deaths in the play alone. Fault:
      - "you": you died first for your team, were caught alone, or were already dead when it started;
      - "shared": you died, but after the fight had already turned;
      - "team": you didn't die in it.
    """
    game = game or GameState(timeline, participants)
    if not game.frame_ms or not game.events:
        return {"costly": [], "gains": [], "peak": None, "low": None}
    allies = {pid for pid, t in game.team_of.items() if t == team_id} - {participant_id}
    kills = [e for e in game.events if e.kind == "kill"]
    my_deaths = [e for e in kills if e.victim == participant_id]

    plays = _plays(game.events)
    befores, afters, mine = [], [], []
    for play in plays:
        before = game.state(play[0].t_ms, inclusive=False)
        befores.append(_from_side(before, team_id))
        afters.append(_from_side(_apply(before, play), team_id))
        own = [e for e in play if e.kind == "kill" and e.victim == participant_id]
        mine.append(_from_side(_apply(before, own), team_id))
    p_before = model.predict(befores)
    p_after = model.predict(afters)
    p_mine = model.predict(mine)

    out = []
    for play, pb, pa, pm in zip(plays, p_before, p_after, p_mine, strict=True):
        swing = float(pa - pb)
        if abs(swing) < MIN_SWING:
            continue
        start, end = play[0].t_ms, play[-1].t_ms
        died_in = [e for e in play if e.kind == "kill" and e.victim == participant_id]
        died_before = (not died_in) and any(0 < start - d.t_ms <= respawn_ms(d.t_ms) for d in my_deaths)
        team_deaths = [e for e in play if e.kind == "kill" and e.victim in allies | {participant_id}]
        first_down = bool(died_in) and team_deaths[0].victim == participant_id
        alone = any(_caught_alone(d, kills, allies) for d in died_in)
        if swing < 0:
            fault = "you" if (first_down or alone or died_before) else ("shared" if died_in else "team")
        else:
            fault = "team"
        title, detail = _describe_play(play, team_id, bool(died_in), died_before)
        if alone:
            detail = "You were caught alone, with no teammate in the fight."
        elif first_down and len(team_deaths) > 1:
            detail = "You went down first, and the fight fell apart from there."
        elif first_down:
            detail = "You were the one who died."
        out.append(
            {
                "minute": round(start / 60_000, 2),
                "end_minute": round(end / 60_000, 2),
                "title": title,
                "detail": detail,
                "fault": fault,
                "caught_alone": alone,
                "you_died": bool(died_in),
                "dead_before": died_before,
                "win_prob_before": round(float(pb), 4),
                "win_prob_after": round(float(pa), 4),
                "swing": round(swing, 4),
                "your_part": round(float(pm - pb), 4) if died_in else 0.0,
                "enemy_objectives": [e.kind for e in play if e.kind != "kill" and e.team != team_id],
            }
        )

    probs = model.predict([_from_side(game.state(t), team_id) for t in game.frame_ms])
    peak_i, low_i = int(np.argmax(probs)), int(np.argmin(probs))
    costly = sorted((p for p in out if p["swing"] < 0), key=lambda p: p["swing"])
    gains = sorted((p for p in out if p["swing"] > 0), key=lambda p: -p["swing"])
    return {
        "costly": costly,
        "gains": gains,
        "peak": {"minute": round(game.frame_ms[peak_i] / 60_000, 1), "win_prob": round(float(probs[peak_i]), 4)},
        "low": {"minute": round(game.frame_ms[low_i] / 60_000, 1), "win_prob": round(float(probs[low_i]), 4)},
    }
