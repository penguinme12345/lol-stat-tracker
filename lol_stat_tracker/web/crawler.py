"""Background crawler that collects ranked games for the population models.

It only runs when no player sync is waiting, does one small step at a time (one league page or one game), and stays
under an hourly budget, so lookups from real users always come first on the shared Riot key.
"""

from __future__ import annotations

import logging
import random
import time
from collections import deque
from collections.abc import Callable
from datetime import timedelta

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from lol_stat_tracker.riot_client import (
    APEX_TIERS,
    DIVISIONS,
    PLATFORM_ROUTING,
    RANKED_SOLO_QUEUE_ID,
    TIERS,
    RiotAPIError,
)
from lol_stat_tracker.web.models import CrawlSeed, Match, Player, utcnow
from lol_stat_tracker.web.service import ClientFactory, _ensure_match

logger = logging.getLogger(__name__)

# Recent ranked games taken from each seed player, and how long before a seed is crawled again.
GAMES_PER_SEED = 10
RECRAWL_AFTER = timedelta(days=7)
SEEDS_PER_PAGE = 25


class Crawler:
    def __init__(
        self,
        client_factory: ClientFactory,
        matches_per_hour: int,
        platforms: tuple[str, ...] = (),
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        self.client_factory = client_factory
        self.matches_per_hour = matches_per_hour
        self.platforms = tuple(p for p in platforms if p in PLATFORM_ROUTING)
        self._clock = clock
        self._rng = rng or random.Random()  # noqa: S311 - sampling, not security
        self._fetched: deque[float] = deque()
        # (match_id, region, tier) waiting to be fetched, from the seed being crawled.
        self._pending: deque[tuple[str, str, str]] = deque()

    @property
    def enabled(self) -> bool:
        return self.matches_per_hour > 0

    def _budget_left(self) -> bool:
        now = self._clock()
        while self._fetched and now - self._fetched[0] > 3600:
            self._fetched.popleft()
        return len(self._fetched) < self.matches_per_hour

    def step(self, session_scope) -> bool:
        """Do one unit of work. Returns False when there was nothing to do (or the budget is spent)."""
        if not self.enabled or not self._budget_left():
            return False
        try:
            with session_scope() as session:
                if self._pending:
                    return self._fetch_one(session)
                if self._queue_seed(session):
                    return True
                return self._add_seeds(session)
        except RiotAPIError as exc:
            logger.warning("Crawler step failed: %s", exc)
            return False

    def _fetch_one(self, session: Session) -> bool:
        match_id, region, tier = self._pending.popleft()
        if session.get(Match, match_id) is not None:
            return True
        match, fetched = _ensure_match(session, self.client_factory(region), match_id)
        if match.rank_tier is None:
            match.rank_tier = tier
        if fetched:
            self._fetched.append(self._clock())
        return True

    def _queue_seed(self, session: Session) -> bool:
        cutoff = utcnow() - RECRAWL_AFTER
        seed = session.scalars(
            select(CrawlSeed)
            .where(or_(CrawlSeed.crawled_at.is_(None), CrawlSeed.crawled_at < cutoff))
            .order_by(CrawlSeed.crawled_at.is_not(None), CrawlSeed.crawled_at, CrawlSeed.added_at)
            .limit(1)
        ).first()
        if seed is None:
            return False
        seed.crawled_at = utcnow()
        region = PLATFORM_ROUTING.get(seed.platform)
        if region is None:
            return True
        ids = self.client_factory(region).get_match_ids(seed.puuid, count=GAMES_PER_SEED, queue=RANKED_SOLO_QUEUE_ID)
        known = set(session.scalars(select(Match.match_id).where(Match.match_id.in_(ids))).all()) if ids else set()
        self._pending.extend((mid, region, seed.tier) for mid in ids if mid not in known)
        return True

    def _platforms(self, session: Session) -> list[str]:
        if self.platforms:
            return list(self.platforms)
        used = session.scalars(select(Player.platform).distinct()).all()
        return [p for p in used if p in PLATFORM_ROUTING] or ["na1"]

    def _pick_tier(self, session: Session) -> str:
        """Favour the ranks our users play at, but keep every tier in the mix."""
        counts = dict(
            session.execute(
                select(Player.tier, func.count()).where(Player.tier.is_not(None)).group_by(Player.tier)
            ).all()
        )
        weights = [1.0 + 4.0 * counts.get(t, 0) / max(sum(counts.values()), 1) * len(TIERS) for t in TIERS]
        return self._rng.choices(TIERS, weights=weights)[0]

    def _add_seeds(self, session: Session) -> bool:
        platform = self._rng.choice(self._platforms(session))
        tier = self._pick_tier(session)
        division = self._rng.choice(DIVISIONS)
        page = 1 if tier in APEX_TIERS else self._rng.randint(1, 3)
        entries = self.client_factory(PLATFORM_ROUTING[platform]).get_league_page(platform, tier, division, page)
        candidates = [e for e in entries if e.get("puuid")]
        self._rng.shuffle(candidates)
        added = 0
        for entry in candidates[:SEEDS_PER_PAGE]:
            if session.get(CrawlSeed, entry["puuid"]) is None:
                session.add(CrawlSeed(puuid=entry["puuid"], platform=platform, tier=tier))
                added += 1
        logger.info("Crawler added %d seeds from %s %s %s page %d", added, platform, tier, division, page)
        return added > 0
