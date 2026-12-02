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
