"""Background worker that runs sync jobs one at a time.

All users share one Riot key, so running jobs serially is what keeps us inside its rate limit; the
queue position shown to users comes from the jobs table. The worker runs as a thread inside the web
process (RUN_WORKER=1, the default) so a single small instance is enough to host the app.
"""

from __future__ import annotations

import logging
import threading

from lol_stat_tracker.web import achievements, population
from lol_stat_tracker.web.crawler import Crawler
from lol_stat_tracker.web.db import Database
from lol_stat_tracker.web.ml_jobs import maybe_train_win_probability
from lol_stat_tracker.web.service import ClientFactory, claim_next_job, requeue_interrupted_jobs, run_sync

logger = logging.getLogger(__name__)


class SyncWorker:
    def __init__(
        self,
        db: Database,
        client_factory: ClientFactory,
        match_count: int,
        idle_seconds: float = 5.0,
        win_model_min_games: int = 150,
        win_model_max_games: int = 4000,
        crawler: Crawler | None = None,
        population_min_rows: int = 3000,
        population_max_rows: int = 200000,
        server_training: bool = True,
    ):
        self.db = db
        self.server_training = server_training
        self.crawler = crawler
        self.population_min_rows = population_min_rows
        self.population_max_rows = population_max_rows
        self.win_model_min_games = win_model_min_games
        self.win_model_max_games = win_model_max_games
        self.client_factory = client_factory
        self.match_count = match_count
        self.idle_seconds = idle_seconds
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._stale_checked = False

    def start(self) -> None:
        with self.db.session() as session:
            requeued = requeue_interrupted_jobs(session)
        if requeued:
            logger.info("Requeued %d interrupted sync jobs", requeued)
        self._thread = threading.Thread(target=self._loop, name="sync-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=10)

    def notify(self) -> None:
        self._wake.set()

    def run_once(self) -> bool:
        """Claim and run one queued job. Returns False when the queue is empty."""
        with self.db.session() as session:
            job = claim_next_job(session)
            job_id = job.id if job else None
        if job_id is None:
            return False
        run_sync(self.db.session, job_id, self.client_factory, self.match_count)
        return True

    def train_models(self) -> bool:
        """Retrain shared models if enough new games arrived. Runs only when no sync is waiting."""
        trained = maybe_train_win_probability(self.db.session, self.win_model_min_games, self.win_model_max_games)
        trained |= population.maybe_train(self.db.session, self.population_min_rows, self.population_max_rows)
        return trained

    def background_step(self) -> bool:
        """One small piece of background work, in priority order. False when there's nothing to do."""
        if self.server_training:
            if not self._stale_checked:
                # Once per start: rows from an older feature extraction are read again before training uses them.
                with self.db.session() as session:
                    restaged = population.mark_stale(session)
                self._stale_checked = True
                if restaged:
                    logger.info("Re-extracting %d games stored with older features", restaged)
                    return True
            with self.db.session() as session:
                if population.extract_pending(session, limit=25):
                    return True
            if self.train_models():
                return True
        with self.db.session() as session:
            # Games stored before achievements existed join the site-wide counts a few at a time.
            if achievements.count_pending(session, limit=25):
                return True
        return bool(self.crawler and self.crawler.step(self.db.session))

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                if self.run_once() or self.background_step():
                    continue
            except Exception:
                logger.exception("Sync worker loop error")
            self._wake.wait(self.idle_seconds)
            self._wake.clear()
