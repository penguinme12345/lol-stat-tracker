"""Database engine and session factory."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    pass


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        engine = create_engine(url, connect_args={"check_same_thread": False})

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_connection, _record) -> None:  # pragma: no cover - trivial
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

        return engine
    return create_engine(url, pool_pre_ping=True)


class Database:
    def __init__(self, url: str) -> None:
        self.engine = make_engine(url)
        self.session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    def create_all(self) -> None:
        from lol_stat_tracker.web import models  # noqa: F401  (register tables)

        Base.metadata.create_all(self.engine)

    def add_missing_columns(self) -> list[str]:
        """Add columns the models have but existing tables lack, for databases made by create_all, not Alembic.

        create_all makes missing tables but never changes existing ones, so a local database built before a
        migration added a column would fail on every query. The server uses Alembic and doesn't need this.
        Returns the "table.column" names that were added.
        """
        from sqlalchemy import inspect, literal, text

        from lol_stat_tracker.web import models  # noqa: F401  (register tables)

        existing_tables = set(inspect(self.engine).get_table_names())
        added: list[str] = []
        with self.engine.begin() as conn:
            for table in Base.metadata.sorted_tables:
                if table.name not in existing_tables:
                    continue
                have = {c["name"] for c in inspect(conn).get_columns(table.name)}
                for column in table.columns:
                    if column.name in have:
                        continue
                    ddl = f'ALTER TABLE "{table.name}" ADD COLUMN "{column.name}" '
                    ddl += column.type.compile(dialect=self.engine.dialect)
                    value = None
                    server_default = column.server_default
                    if server_default is not None and hasattr(server_default, "arg"):
                        arg = server_default.arg
                        value = arg if isinstance(arg, str) else str(arg.compile(dialect=self.engine.dialect))
                    elif column.default is not None and column.default.is_scalar:
                        value = str(
                            literal(column.default.arg, column.type).compile(
                                dialect=self.engine.dialect, compile_kwargs={"literal_binds": True}
                            )
                        )
                    if value is not None:
                        # Existing rows get the default, the same value a new row would get.
                        ddl += f" DEFAULT {value}"
                        if not column.nullable:
                            ddl += " NOT NULL"
                    # With no default, a NOT NULL column can't be added to a table that has rows: leave it nullable.
                    conn.execute(text(ddl))
                    added.append(f"{table.name}.{column.name}")
        return added

    @contextmanager
    def session(self) -> Iterator[Session]:
        session = self.session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
