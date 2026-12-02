"""Optional AI write-up: Claude turns the coaching the site already computed into a short note in plain words.

Off by default. It never sees raw games or computes anything new: it gets the finished numbers (focus goal, rank
comparison, form, what-ifs) and is told to explain only those. A check rejects any write-up that mentions a number
that isn't in what it was given. Each report gets at most one write-up, stored with the report, and a site-wide
daily cap bounds the cost.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, update
from sqlalchemy.exc import IntegrityError

from lol_stat_tracker.web.db import Database
from lol_stat_tracker.web.models import WriteupClaim, WriteupUsage

logger = logging.getLogger(__name__)

# Models that accept the server-side refusal fallback; for any other model the request is sent without it.
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}

SYSTEM_PROMPT = """You write a short coaching note for a League of Legends player, based only on an analysis that \
has already been done. The analysis is given to you as JSON.

Rules:
- Use only the facts in the JSON. Don't add stats, percentages, champion or matchup advice, or tips that aren't there.
- Any number you write must appear in the JSON (you may round it, or write a 0-1 share as a percent).
- Say "goes with" or "usually", not "causes", for anything that comes from a model.
- If "confidence" is "low", say the numbers are still settling.
- Write to the player as "you". Friendly and direct, no hype. 90 to 150 words, two short paragraphs, plain text with \
no headings, lists or markdown.
- Lead with the one focus goal and why it matters, then what's going well, then recent form. If "also_work_on" \
is there, name its first item in one sentence. If "how_you_die" is there, use it to say how the deaths happen \
instead of just "die less"."""


class WriteupUnavailable(Exception):
    """The write-up can't be made right now; the message is safe to show the player."""


def facts(report: dict[str, Any], games_analyzed: int) -> dict[str, Any] | None:
    """The computed numbers the write-up may use. None when there's no coaching to write about."""
    coaching = report.get("coaching")
    if not coaching:
        return None
    focus = coaching.get("focus")
    population = report.get("population") or {}
    out: dict[str, Any] = {
        "games_analyzed": games_analyzed,
        "summary": coaching.get("summary"),
        "confidence": (coaching.get("evidence") or {}).get("reliability"),
        "recent_form": (coaching.get("form") or {}).get("text"),
        "performance_score": (coaching.get("performance") or {}).get("value"),
        "performance_note": (coaching.get("performance") or {}).get("text"),
        "strengths": [s["text"] for s in coaching.get("strengths", [])],
        "weaknesses": [w["text"] for w in coaching.get("weaknesses", [])],
        "what_ifs": [w["text"] for w in coaching.get("what_ifs", [])],
        "personal_adjustment": (coaching.get("personal_adjustment") or {}).get("text"),
        "also_work_on": [{"goal": n["headline"], "why": n["why"]} for n in coaching.get("next_up") or []],
        "how_you_die": [
            p["text"] for p in ((coaching.get("deaths") or {}).get("patterns") or []) if p.get("stands_out")
        ],
    }
    if focus:
        progress = focus.get("progress") or {}
        out["focus"] = {
            "goal": focus.get("headline"),
            "why": focus.get("why"),
            "how": focus.get("tip"),
            "trend": progress.get("trend"),
            "last_10_games": _round(progress.get("recent")),
            "previous_10_games": _round(progress.get("previous")),
        }
    if population.get("stats"):
        out["compared_with"] = {
            "role": population.get("role"),
            "tier": population.get("tier"),
            "stats": [
                {
                    "stat": s["stat"],
                    "you": _round(s["you"]),
                    "typical": _round(s["median"]),
                    "better_than_pct_of_games": round(s["better_than_pct"]),
                }
                for s in population["stats"]
            ],
        }
    return {k: v for k, v in out.items() if v not in (None, [], "")}


def _round(x: float | None) -> float | None:
    return None if x is None else round(float(x), 2)


_NUMBER = re.compile(r"(?<![\w.])[-+−]?\d+(?:[.,]\d+)?")


def _numbers(text: str) -> list[float]:
    return [float(m.group().replace("−", "-").replace(",", "")) for m in _NUMBER.finditer(text)]


def unsupported_numbers(text: str, given: dict[str, Any]) -> list[float]:
    """Numbers in `text` that don't match anything in `given` (after rounding, or as a percent of a 0-1 share)."""
    # Only numbers grounded in the facts (keys included, e.g. "last_10_games"), plus 100 for "out of 100".
    allowed: set[float] = {100.0}
    for value in _numbers(json.dumps(given, ensure_ascii=False).replace("_", " ")):
        for v in (value, abs(value)):
            allowed |= {v, round(v), round(v, 1)}
            if abs(v) <= 1:
                allowed |= {round(v * 100), round(v * 100, 1)}
    return [n for n in _numbers(text) if abs(n) not in allowed and n not in allowed]


class Writer:
    """Makes write-ups with the Anthropic API. The daily cap and per-player claims are kept in the database."""

    def __init__(self, client: Any, model: str) -> None:
        self.client = client
        self.model = model

    def write(self, given: dict[str, Any]) -> str:
        import anthropic

        kwargs: dict[str, Any] = {}
        if self.model in _FALLBACK_MODELS:
            kwargs = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=4000,
                output_config={"effort": "low"},
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": json.dumps(given, ensure_ascii=False, indent=1)}],
                **kwargs,
            )
        except anthropic.RateLimitError as exc:
            raise WriteupUnavailable("The write-up service is busy. Try again in a minute.") from exc
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
            logger.warning("Write-up request failed: %s", exc)
            raise WriteupUnavailable("The write-up couldn't be made right now. Try again later.") from exc
        if response.stop_reason == "refusal":
            raise WriteupUnavailable("The write-up couldn't be made for this report.")
        text = "\n\n".join(b.text.strip() for b in response.content if b.type == "text" and b.text.strip())
        if not text:
            raise WriteupUnavailable("The write-up came back empty. Try again later.")
        extra = unsupported_numbers(text, given)
        if extra:
            # A number we didn't compute could be made up; don't show it.
            logger.warning("Write-up rejected, numbers not in the analysis: %s", extra)
            raise WriteupUnavailable("The write-up didn't match the numbers on this page, so it was left out.")
        return text


def default_writer(enabled: bool, model: str) -> Writer | None:
    import os

    if not enabled or not os.getenv("ANTHROPIC_API_KEY", "").strip():
        return None
    import anthropic

    return Writer(anthropic.Anthropic(), model)


# A claim older than this is from a request that died; it no longer blocks a new one.
CLAIM_TIMEOUT = timedelta(minutes=3)


def claim(db: Database, puuid: str) -> bool:
    """Mark a write-up for this player as in progress. False if another request already holds it."""
    now = datetime.now(UTC)
    with db.session() as session:
        session.execute(
            delete(WriteupClaim).where(WriteupClaim.puuid == puuid, WriteupClaim.claimed_at < now - CLAIM_TIMEOUT)
        )
    try:
        with db.session() as session:
            session.add(WriteupClaim(puuid=puuid, claimed_at=now))
    except IntegrityError:
        return False
    return True


def release(db: Database, puuid: str) -> None:
    with db.session() as session:
        session.execute(delete(WriteupClaim).where(WriteupClaim.puuid == puuid))


def reserve_daily_slot(db: Database, per_day: int) -> bool:
    """Count one new write-up against today's cap, atomically across processes. False when the cap is reached."""
    day = datetime.now(UTC).date().isoformat()
    try:
        with db.session() as session:
            session.add(WriteupUsage(day=day, count=0))
    except IntegrityError:
        pass  # today's row already exists
    with db.session() as session:
        result = session.execute(
            update(WriteupUsage)
            .where(WriteupUsage.day == day, WriteupUsage.count < per_day)
            .values(count=WriteupUsage.count + 1)
        )
        return result.rowcount == 1
