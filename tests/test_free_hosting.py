"""The free-hosting setup: models trained on a PC, exported, and loaded by a server that doesn't train."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from test_ml import _population_frame
from test_web import FakeRiot

from lol_stat_tracker import pc
from lol_stat_tracker.ml import bundle, population, registry
from lol_stat_tracker.web.app import create_app
from lol_stat_tracker.web.db import Database
from lol_stat_tracker.web.models import Match, MLModel, ParticipantGame, pack
from lol_stat_tracker.web.settings import Settings
from lol_stat_tracker.web.worker import SyncWorker


def pc_database_with_population(path, n_games: int = 400) -> Database:
    db = Database(f"sqlite:///{path}")
    db.create_all()
    frame = _population_frame(n_games)
    with db.session() as session:
        for match_id in frame["match_id"].unique():
            session.add(Match(match_id=match_id, region="americas", queue_id=420, game_end_ms=1, payload=pack({})))
        session.flush()
        for i, row in enumerate(frame.to_dict("records")):
            features = {k: v for k, v in row.items() if k not in {"match_id", "role", "tier", "win"}}
            session.add(
                ParticipantGame(
                    match_id=row["match_id"],
                    puuid=f"p{i}",
                    role=row["role"],
                    tier=row["tier"],
                    win=bool(row["win"]),
                    features=features,
                )
            )
    return db


def test_pc_train_and_export_then_server_imports(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(population, "MIN_ROLE_ROWS", 200)
    pc_db_path = tmp_path / "pc.db"
    pc_database_with_population(pc_db_path)
    out = tmp_path / "published"

    assert pc.main(["--db", str(pc_db_path), "train"]) == 0
    printed = capsys.readouterr().out
    assert "Win chance: not enough games" in printed and "MIDDLE:" in printed
    assert pc.main(["--db", str(pc_db_path), "export", "--out", str(out)]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert {m["name"] for m in manifest["models"]} == {population.MODEL_NAME, population.BENCHMARK_NAME}

    server = Database(f"sqlite:///{tmp_path / 'server.db'}")
    server.create_all()
    with server.session() as session:
        assert set(bundle.import_bundle(session, out)) == {population.MODEL_NAME, population.BENCHMARK_NAME}
    with server.session() as session:
        assert bundle.import_bundle(session, out) == []  # unchanged files aren't imported twice
        models, row = registry.load_active(session, population.MODEL_NAME, population.POPULATION_VERSION)
        assert "MIDDLE" in models and row.metrics["roles"]["MIDDLE"]["trained"]
        benchmarks, _ = registry.load_active(session, population.BENCHMARK_NAME, population.POPULATION_VERSION)
        assert "MIDDLE:GOLD" in benchmarks["buckets"]


def test_tampered_bundle_is_skipped(tmp_path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'a.db'}")
    db.create_all()
    with db.session() as session:
        registry.save_model(session, population.BENCHMARK_NAME, {"buckets": {}}, population.POPULATION_VERSION, 1, {})
    with db.session() as session:
        bundle.export(session, tmp_path / "out")
    (tmp_path / "out" / f"{population.BENCHMARK_NAME}.bin").write_bytes(b"not the model")
    other = Database(f"sqlite:///{tmp_path / 'b.db'}")
    other.create_all()
    with other.session() as session:
        assert bundle.import_bundle(session, tmp_path / "out") == []
        assert session.query(MLModel).count() == 0


def test_server_loads_bundle_at_startup(tmp_path, monkeypatch) -> None:
    db = Database(f"sqlite:///{tmp_path / 'pc.db'}")
    db.create_all()
    with db.session() as session:
        registry.save_model(session, population.BENCHMARK_NAME, {"buckets": {}}, population.POPULATION_VERSION, 7, {})
    with db.session() as session:
        bundle.export(session, tmp_path / "published")
    monkeypatch.setattr(bundle, "BUNDLE_DIR", tmp_path / "published")

    server = Database(f"sqlite:///{tmp_path / 'server.db'}")
    settings = Settings(database_url="unused", riot_api_key="t", run_worker=False, allowed_origins=())
    app = create_app(settings=settings, db=server, client_factory=lambda r: FakeRiot("americas"), start_worker=False)
    with TestClient(app):
        pass
    with server.session() as session:
        row = registry.active_row(session, population.BENCHMARK_NAME, population.POPULATION_VERSION)
        assert row is not None and row.n_games == 7 and row.metrics["bundle_sha256"]


def test_server_without_training_does_no_background_work(tmp_path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'web.db'}")
    db.create_all()
    with db.session() as session:
        session.add(
            Match(match_id="NA1_1", region="americas", queue_id=420, game_end_ms=1, payload=pack({}), timeline=pack({}))
        )
    worker = SyncWorker(db, lambda r: FakeRiot("americas"), 10, server_training=False, population_min_rows=1)
    # The only light job it does is a one-time pass adding stored games to the achievement counts.
    assert worker.background_step() is True
    assert worker.background_step() is False
    with db.session() as session:
        match = session.get(Match, "NA1_1")
        assert match.participants_extracted is False
        assert match.achievements_counted is True


def test_pc_commands_explain_missing_pieces(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.delenv("RIOT_API_KEY", raising=False)
    monkeypatch.setattr(pc, "load_dotenv", lambda *_: None, raising=False)
    db = str(tmp_path / "pc.db")
    assert pc.main(["--db", db, "export", "--out", str(tmp_path / "o")]) == 1
    assert "Run train first" in capsys.readouterr().out


@pytest.mark.parametrize("value, expected", [("0", False), ("false", False), ("1", True)])
def test_server_training_setting(monkeypatch, value, expected) -> None:
    monkeypatch.setenv("SERVER_TRAINING", value)
    assert Settings().server_training is expected


def test_server_trained_models_survive_a_restart_when_training_on_server(tmp_path) -> None:
    pc_db = Database(f"sqlite:///{tmp_path / 'pc.db'}")
    pc_db.create_all()
    with pc_db.session() as session:
        registry.save_model(session, population.BENCHMARK_NAME, {"from": "pc"}, population.POPULATION_VERSION, 1, {})
    with pc_db.session() as session:
        bundle.export(session, tmp_path / "out")

    server = Database(f"sqlite:///{tmp_path / 'server.db'}")
    server.create_all()
    with server.session() as session:
        registry.save_model(
            session, population.BENCHMARK_NAME, {"from": "server"}, population.POPULATION_VERSION, 9, {}
        )
    with server.session() as session:
        assert bundle.import_bundle(session, tmp_path / "out", keep_server_trained=True) == []
        assert registry.active_row(session, population.BENCHMARK_NAME).n_games == 9
    # A server that doesn't train takes the PC's model instead.
    with server.session() as session:
        assert bundle.import_bundle(session, tmp_path / "out") == [population.BENCHMARK_NAME]


def test_pc_database_adds_columns_from_newer_migrations(tmp_path):
    # A PC database made before a migration added columns: create_all alone leaves them out.
    path = tmp_path / "pc.db"
    old = Database(f"sqlite:///{path}")
    old.create_all()
    with old.session() as session:
        session.add(Match(match_id="NA1_1", region="americas", queue_id=420, game_end_ms=1, payload=pack({})))
    with old.engine.begin() as conn:
        conn.exec_driver_sql("ALTER TABLE matches DROP COLUMN achievements_counted")
        conn.exec_driver_sql("ALTER TABLE player_matches DROP COLUMN achievements")
    old.engine.dispose()

    db = pc._database(path)
    with db.session() as session:
        match = session.get(Match, "NA1_1")
        assert match.achievements_counted is False
    assert db.add_missing_columns() == []
