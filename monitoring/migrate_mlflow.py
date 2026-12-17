"""Copy an existing MLflow SQLite store (mlflow.db) into the Postgres tracking database.

Experiments, runs, metrics, params, tags, datasets, logged models and the Model Registry (versions + aliases)
are copied row by row. Artifacts are not moved: experiments keep their artifact_location (e.g. ./mlruns).

    python -m monitoring.migrate_mlflow                  # from the repo root; source defaults to ./mlflow.db
    python -m monitoring.migrate_mlflow --source path/to/mlflow.db

Both stores must be at the same MLflow schema version (same MLflow install). Refuses to run when the
target already holds runs, so it cannot duplicate history.
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from mlflow.tracking import MlflowClient
from sqlalchemy import Boolean, MetaData, create_engine, func, select, text
from sqlalchemy.dialects.postgresql import insert

from . import common as c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=c.ROOT / "mlflow.db")
    args = ap.parse_args()

    target = c.TRACKING_URI
    if not target.startswith("postgresql"):
        raise SystemExit("MLFLOW_TRACKING_URI is not Postgres: set DATABASE_URL (or MLFLOW_TRACKING_URI) first.")
    if not args.source.is_file():
        raise SystemExit(f"No SQLite store at {args.source}")

    MlflowClient(tracking_uri=target).search_experiments()      # creates MLflow's tables in Postgres
    src = create_engine(f"sqlite:///{args.source.resolve().as_posix()}")
    dst = create_engine(target)
    src_meta, dst_meta = MetaData(), MetaData()
    src_meta.reflect(src)
    dst_meta.reflect(dst)

    with sqlite3.connect(args.source) as con:
        src_version = con.execute("SELECT version_num FROM alembic_version").fetchone()[0]
    with dst.connect() as conn:
        dst_version = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
        dst_runs = conn.execute(select(func.count()).select_from(dst_meta.tables["runs"])).scalar()
    if src_version != dst_version:
        raise SystemExit(f"Schema mismatch: SQLite {src_version} vs Postgres {dst_version}. "
                         f"Run `mlflow db upgrade sqlite:///{args.source}` first.")
    if dst_runs:
        raise SystemExit(f"Postgres already has {dst_runs} run(s); refusing to merge histories.")

    copied = {}
    with src.connect() as s, dst.begin() as d:
        for table in dst_meta.sorted_tables:                    # parents before children (foreign keys)
            if table.name == "alembic_version" or table.name not in src_meta.tables:
                continue
            rows = [dict(r._mapping) for r in s.execute(select(src_meta.tables[table.name]))]
            if not rows:
                continue
            bools = [col.name for col in table.columns if isinstance(col.type, Boolean)]
            for r in rows:                                      # SQLite stores booleans as 0/1
                for b in bools:
                    if r.get(b) is not None:
                        r[b] = bool(r[b])
            d.execute(insert(table).values(rows).on_conflict_do_nothing())   # keeps MLflow's seeded rows
            copied[table.name] = len(rows)

        # Move id sequences past the copied ids so new experiments/rows do not collide
        for table in dst_meta.sorted_tables:
            for col in table.primary_key.columns:
                seq = d.execute(text("SELECT pg_get_serial_sequence(:t, :c)"),
                                {"t": f'"{table.name}"', "c": col.name}).scalar()
                if seq:
                    d.execute(text(f'SELECT setval(:s, COALESCE((SELECT MAX("{col.name}") FROM "{table.name}"), 0) + 1, false)'),
                              {"s": seq})

    for name, n in copied.items():
        print(f"{name:32s} {n:6d}")
    print(f"Copied {sum(copied.values())} rows from {args.source.name} into the Postgres MLflow store.")


if __name__ == "__main__":
    main()
