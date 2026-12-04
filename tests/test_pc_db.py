"""An older PC database gains columns added since it was made."""

import sqlite3

from sqlalchemy import select

from lol_stat_tracker import pc
from lol_stat_tracker.web.models import Match, PlayerMatch, pack


def test_old_pc_db_gets_new_columns(tmp_path) -> None:
    path = tmp_path / "pc.db"
    db = pc._database(path)
    with db.session() as session:
        session.add(Match(match_id="NA1_1", region="americas", queue_id=420, game_end_ms=1, payload=pack({})))
    # Simulate a pc.db from before achievements existed.
    con = sqlite3.connect(path)
    con.execute("ALTER TABLE matches DROP COLUMN achievements_counted")
    con.execute("ALTER TABLE player_matches DROP COLUMN achievements")
    con.commit()
    con.close()

    db = pc._database(path)
    with db.session() as session:
        match = session.scalars(select(Match)).one()
        assert match.achievements_counted is False
        assert session.scalars(select(PlayerMatch)).all() == []
    assert pc._add_missing_columns(db.engine) == []
