"""Python-клиент для in-database feature store на PostgreSQL."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import psycopg
from psycopg import sql

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"
DEFAULT_DSN = "postgresql://postgres:postgres@localhost:5432/featurestore"


def get_dsn(cli_value: str | None = None) -> str:
    """DSN: аргумент командной строки > переменная FS_DSN > значение по умолчанию."""
    return cli_value or os.environ.get("FS_DSN") or DEFAULT_DSN


class FeatureStore:
    def __init__(self, conn: psycopg.Connection):
        self.conn = conn

    @classmethod
    def connect(cls, dsn: str | None = None) -> "FeatureStore":
        return cls(psycopg.connect(get_dsn(dsn), autocommit=False))

    # ---------- установка ----------
    def install(self, reset: bool = False, commit: bool = True) -> None:
        """Создаёт схемы и функции. reset=True удаляет всё и создаёт заново."""
        with self.conn.cursor() as cur:
            if reset:
                cur.execute("DROP SCHEMA IF EXISTS fs CASCADE")
                cur.execute("DROP SCHEMA IF EXISTS fs_data CASCADE")
            for name in ("01_schema.sql", "02_functions.sql"):
                cur.execute((SQL_DIR / name).read_text(encoding="utf-8"))
        if commit:
            self.conn.commit()

    def server_version(self) -> str:
        return self.conn.execute("SHOW server_version").fetchone()[0]

    # ---------- метаданные ----------
    def register_group(self, name: str, entity: str, features: dict[str, str],
                       ttl: str | None = None, description: str | None = None) -> int:
        row = self.conn.execute(
            "SELECT fs.register_feature_group(%s, %s, %s::jsonb, %s::interval, %s)",
            (name, entity, json.dumps(features), ttl, description),
        ).fetchone()
        return row[0]

    def feature_names(self, group: str) -> list[str]:
        rows = self.conn.execute(
            """SELECT d.feature_name FROM fs.feature_definition d
               JOIN fs.feature_group g USING (group_id)
               WHERE g.group_name = %s ORDER BY d.feature_id""", (group,)).fetchall()
        return [r[0] for r in rows]

    # ---------- загрузка ----------
    def ingest(self, group: str, df: pd.DataFrame) -> int:
        """Загрузка истории признаков в offline-таблицу через COPY.
        Колонки df: entity_id, event_ts и признаки группы."""
        table = self.conn.execute(
            "SELECT offline_table FROM fs.feature_group WHERE group_name = %s", (group,)
        ).fetchone()[0]
        return self._copy_df(table, df)

    def load_table(self, table: str, df: pd.DataFrame) -> int:
        return self._copy_df(table, df)

    def _copy_df(self, table: str, df: pd.DataFrame) -> int:
        schema, _, name = table.rpartition(".")
        ident = (sql.Identifier(schema, name) if schema else sql.Identifier(name))
        cols = sql.SQL(", ").join(sql.Identifier(c) for c in df.columns)
        with self.conn.cursor() as cur:
            with cur.copy(sql.SQL("COPY {} ({}) FROM STDIN").format(ident, cols)) as cp:
                for row in df.itertuples(index=False, name=None):
                    cp.write_row([None if pd.isna(v) else v for v in row])
        self.conn.commit()
        return len(df)

    # ---------- offline / online ----------
    def build_training_set(self, group: str, labels_table: str, out_table: str,
                           features: Sequence[str] | None = None,
                           leaky: bool = False) -> pd.DataFrame:
        self.conn.execute(f"DROP TABLE IF EXISTS {out_table}")
        self.conn.execute(
            "SELECT fs.build_training_set(%s, %s, %s, %s, %s)",
            (group, labels_table, out_table, list(features) if features else None, leaky))
        self.conn.commit()
        schema, _, name = out_table.rpartition(".")
        table = sql.Identifier(schema, name) if schema else sql.Identifier(name)
        cols = sql.SQL(", ").join(sql.Identifier(c) for c in self._columns(out_table))
        return self.query_df(sql.SQL("SELECT {} FROM {}").format(cols, table))

    def _columns(self, table: str) -> list[str]:
        """Имена столбцов таблицы в порядке их объявления."""
        schema, _, name = table.rpartition(".")
        rows = self.conn.execute(
            """SELECT column_name FROM information_schema.columns
               WHERE table_schema = coalesce(nullif(%s, ''), current_schema())
                 AND table_name = %s
               ORDER BY ordinal_position""", (schema, name)).fetchall()
        return [r[0] for r in rows]

    def materialize(self, group: str, commit: bool = True) -> int:
        n = self.conn.execute("SELECT fs.materialize_online(%s)", (group,)).fetchone()[0]
        if commit:
            self.conn.commit()
        return n

    def get_online_features(self, group: str, entity_id: int) -> dict | None:
        return self.conn.execute(
            "SELECT fs.get_online_features(%s, %s)", (group, entity_id)).fetchone()[0]

    def quality_report(self, group: str) -> pd.DataFrame:
        return self.query_df(
            """SELECT feature, total_rows, null_rows, null_share, min_value, max_value
               FROM fs.data_quality_report(%s)""", (group,))

    def query_df(self, query, params: tuple | None = None) -> pd.DataFrame:
        with self.conn.cursor() as cur:
            cur.execute(query, params)
            cols = [d.name for d in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=cols)

    def close(self) -> None:
        self.conn.close()
