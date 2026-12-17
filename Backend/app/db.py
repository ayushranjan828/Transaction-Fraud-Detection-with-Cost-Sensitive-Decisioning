"""PostgreSQL persistence for scored transactions (enabled when DATABASE_URL is set).

Every scored transaction is written to `scored_transactions`; the full record is kept as JSONB and the
fields people filter on are also stored as columns. The service keeps the latest rows in memory as a cache
and reloads them from here at startup.
"""
from __future__ import annotations

import logging
from datetime import datetime

from sqlalchemy import (BigInteger, Column, DateTime, Float, Identity, Index, Integer, MetaData, String, Table,
                        create_engine, delete, make_url, select, text)
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.exc import OperationalError

log = logging.getLogger(__name__)

metadata = MetaData()

scored_transactions = Table(
    "scored_transactions", metadata,
    Column("seq", BigInteger, Identity(), primary_key=True),
    Column("transaction_id", String(64), nullable=False, unique=True),
    Column("scored_at", DateTime(timezone=True), nullable=False),
    Column("source", String(32), nullable=False),
    Column("decision", String(16), nullable=False),
    Column("verdict", String(16), nullable=False),
    Column("fraud_probability", Float, nullable=False),
    Column("amount", Float, nullable=False),
    Column("txn_time", Float, nullable=False),
    Column("actual_class", Integer),
    Column("model_version", String(32)),
    Column("record", JSONB, nullable=False),
    Index("ix_scored_transactions_scored_at", "scored_at"),
    Index("ix_scored_transactions_decision", "decision"),
)


def ensure_database(url: str) -> None:
    """Create the target database if it is missing (connects to the server's `postgres` database to do so)."""
    target = make_url(url)
    probe = create_engine(target)
    try:
        with probe.connect():
            return                             # already there: no access to `postgres` needed
    except OperationalError:
        pass                                   # missing (or unreachable: the admin connection will say so)
    finally:
        probe.dispose()
    admin = create_engine(target.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            exists = conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"),
                                  {"n": target.database}).scalar()
            if not exists:
                name = conn.dialect.identifier_preparer.quote(target.database)
                conn.exec_driver_sql(f"CREATE DATABASE {name}")
                log.info("Created database %s", target.database)
    finally:
        admin.dispose()


class TransactionRepository:
    def __init__(self, url: str):
        ensure_database(url)
        self.engine = create_engine(url, pool_pre_ping=True, future=True)
        metadata.create_all(self.engine)       # idempotent: creates the table on first run

    @staticmethod
    def _row(rec: dict) -> dict:
        return {
            "transaction_id": rec["transaction_id"],
            "scored_at": datetime.fromisoformat(rec["scored_at"]),
            "source": rec["source"],
            "decision": rec["decision"],
            "verdict": rec["verdict"],
            "fraud_probability": rec["fraud_probability"],
            "amount": rec["amount"],
            "txn_time": rec["time"],
            "actual_class": rec["actual_class"],
            "model_version": rec["model_version"],
            "record": rec,
        }

    def save_many(self, records: list[dict]) -> None:
        """Insert records; a transaction id scored again replaces its earlier row (as the memory cache does)."""
        if not records:
            return
        rows = list({r["transaction_id"]: self._row(r) for r in records}.values())
        stmt = insert(scored_transactions).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=["transaction_id"],
            set_={c: stmt.excluded[c] for c in rows[0] if c != "transaction_id"},
        )
        with self.engine.begin() as conn:
            conn.execute(stmt)

    def latest(self, limit: int) -> list[dict]:
        """The `limit` most recently scored records, oldest first."""
        q = (select(scored_transactions.c.record)
             .order_by(scored_transactions.c.scored_at.desc(), scored_transactions.c.seq.desc())
             .limit(limit))
        with self.engine.connect() as conn:
            return [r for (r,) in conn.execute(q)][::-1]

    def clear(self) -> None:
        with self.engine.begin() as conn:
            conn.execute(delete(scored_transactions))

    def ping(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.exec_driver_sql("SELECT 1")
            return True
        except Exception:  # noqa: BLE001 - reported through /health
            log.exception("Database ping failed")
            return False
