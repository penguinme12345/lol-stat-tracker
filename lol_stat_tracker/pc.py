"""Train the shared models on your own PC, then ship them with the code.

    uv run python -m lol_stat_tracker.pc collect --server na1 --games 2000
    uv run python -m lol_stat_tracker.pc train
    uv run python -m lol_stat_tracker.pc export

`collect` downloads ranked Solo/Duo games into a local database (data/pc.db by default). It's safe to stop with
Ctrl+C and run again: everything it has fetched is saved, and it carries on from there. It keeps under Riot's rate
limits on its own and under --per-hour, so leave room if your live site uses the same key.

`train` fits the win-chance model and the per-role models and rank benchmarks from those games, and prints how well
each one did on games it hadn't seen. `export` writes them to lol_stat_tracker/web/published_models/. Commit that
folder and redeploy: the server loads the files at startup.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from lol_stat_tracker.config import BASE_DIR

DEFAULT_DB = BASE_DIR / "data" / "pc.db"


def _database(path: Path):
    from lol_stat_tracker.web.db import Database

    path.parent.mkdir(parents=True, exist_ok=True)
    db = Database(f"sqlite:///{path}")
    db.create_all()
    _add_missing_columns(db.engine)
    return db


def _add_missing_columns(engine) -> list[str]:
    """Bring an older pc.db up to date: create_all makes new tables but never adds columns to existing ones.

    The server uses Alembic migrations; this local file only ever gains columns, so adding them is enough.
    Returns the "table.column" names added.
    """
    from sqlalchemy import inspect, text

    from lol_stat_tracker.web.db import Base

    inspector = inspect(engine)
    added = []
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if not inspector.has_table(table.name):
                continue
            have = {c["name"] for c in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in have:
                    continue
                ddl = f'ALTER TABLE "{table.name}" ADD COLUMN "{column.name}" {column.type.compile(engine.dialect)}'
                default = getattr(column.default, "arg", None)
                if isinstance(default, bool):
                    ddl += f" NOT NULL DEFAULT {int(default)}"
                elif isinstance(default, (int, float)):
                    ddl += f" NOT NULL DEFAULT {default}"
                elif isinstance(default, str):
                    ddl += " NOT NULL DEFAULT '" + default.replace("'", "''") + "'"
                conn.execute(text(ddl))
                added.append(f"{table.name}.{column.name}")
    return added


def _counts(db) -> tuple[int, int]:
    from sqlalchemy import func, select

    from lol_stat_tracker.web.models import Match, ParticipantGame

    with db.session() as session:
        games = int(session.scalar(select(func.count()).select_from(Match).where(Match.rank_tier.is_not(None))) or 0)
        rows = int(session.scalar(select(func.count()).select_from(ParticipantGame)) or 0)
    return games, rows


def collect(args: argparse.Namespace) -> int:
    from lol_stat_tracker.web import population
    from lol_stat_tracker.web.app import default_client_factory
    from lol_stat_tracker.web.crawler import Crawler
    from lol_stat_tracker.web.settings import Settings

    if not os.getenv("RIOT_API_KEY", "").strip():
        print("Set RIOT_API_KEY first (in .env or your shell).", file=sys.stderr)
        return 2
    db = _database(args.db)
    crawler = Crawler(default_client_factory(Settings()), args.per_hour, tuple(args.server))
    start_games, _ = _counts(db)
    target = start_games + args.games
    print(f"{start_games} ranked games stored. Collecting until {target} (Ctrl+C stops; run again to resume).")
    last_report = 0.0
    try:
        while True:
            with db.session() as session:
                population.extract_pending(session, limit=50)
            games, rows = _counts(db)
            if games >= target:
                break
            if time.monotonic() - last_report > 30:
                print(f"  {games} games, {rows} player rows")
                last_report = time.monotonic()
            if not crawler.step(db.session):
                time.sleep(5)  # hourly budget spent, or Riot asked us to wait
    except KeyboardInterrupt:
        print("\nStopped. Everything fetched so far is saved.")
    with db.session() as session:
        population.extract_pending(session, limit=10_000)
    games, rows = _counts(db)
    print(f"Done: {games} ranked games, {rows} player rows in {args.db}.")
    return 0


def train(args: argparse.Namespace) -> int:
    from lol_stat_tracker.ml import population as pop
    from lol_stat_tracker.ml import registry
    from lol_stat_tracker.web import ml_jobs
    from lol_stat_tracker.web import population as web_population

    db = _database(args.db)
    with db.session() as session:
        restaged = web_population.mark_stale(session)
    if restaged:
        print(f"Re-reading {restaged} games with the newest stats.")
    with db.session() as session:
        web_population.extract_pending(session, limit=100_000)
    with db.session() as session:
        row = ml_jobs.train_win_probability(session, args.max_games)
    if row is None:
        print("Win chance: not enough games with timelines yet (needs at least 10).")
    else:
        auc = row.metrics["metrics"]["roc_auc"]
        print(f"Win chance: {row.n_games} games, AUC {auc['value']:.3f} (90% range {auc['low']:.3f}-{auc['high']:.3f})")
    with db.session() as session:
        trained = web_population.train(session, args.max_rows)
    if not trained:
        print("Role models: no player rows yet. Run collect first.")
        return 1
    with db.session() as session:
        loaded = registry.active_row(session, pop.MODEL_NAME, pop.POPULATION_VERSION)
        for role, m in ((loaded.metrics or {}).get("roles") or {}).items() if loaded else []:
            if not m.get("trained"):
                print(f"  {role}: {m['rows']} rows, needs {pop.MIN_ROLE_ROWS} to train")
                continue
            auc = m["metrics"]["roc_auc"]
            trusted = m.get("beats_baseline") and (auc.get("low") or 0) > 0.55
            verdict = "trusted, will drive advice" if trusted else "not trusted yet, won't drive advice"
            print(f"  {role}: {m['games']} games, AUC {auc['value']:.3f} (low {auc['low']:.3f}), {verdict}")
    print("Now run: uv run python -m lol_stat_tracker.pc export")
    return 0


def export(args: argparse.Namespace) -> int:
    from lol_stat_tracker.ml import bundle

    db = _database(args.db)
    with db.session() as session:
        entries = bundle.export(session, args.out)
    if not entries:
        print("Nothing to export. Run train first.")
        return 1
    size = sum((args.out / e["file"]).stat().st_size for e in entries) / 1e6
    print(f"Wrote {len(entries)} models ({size:.1f} MB) to {args.out}.")
    print("Commit that folder and redeploy; the server loads them at startup.")
    return 0


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m lol_stat_tracker.pc", description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="local database (default: data/pc.db)")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("collect", help="download ranked games")
    p.add_argument("--server", action="append", default=[], help="e.g. na1, euw1 (repeatable; default na1)")
    p.add_argument("--games", type=int, default=1000, help="new games to collect this run")
    p.add_argument("--per-hour", type=int, default=1200, help="games per hour (each is two Riot calls)")
    p.set_defaults(func=collect)
    p = sub.add_parser("train", help="train the shared models from the collected games")
    p.add_argument("--max-games", type=int, default=20_000, help="newest games used for the win-chance model")
    p.add_argument("--max-rows", type=int, default=500_000, help="newest player rows used for the role models")
    p.set_defaults(func=train)
    p = sub.add_parser("export", help="write the trained models for the server")
    from lol_stat_tracker.ml.bundle import BUNDLE_DIR

    p.add_argument("--out", type=Path, default=BUNDLE_DIR)
    p.set_defaults(func=export)
    args = parser.parse_args(argv)
    if args.command == "collect" and not args.server:
        args.server = ["na1"]
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
