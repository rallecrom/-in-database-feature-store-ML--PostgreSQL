"""Тесты корректности. Каждый тест работает в транзакции и откатывается — данные не остаются."""
import os
import sys
from pathlib import Path

import psycopg
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fsclient import FeatureStore, get_dsn  # noqa: E402


@pytest.fixture()
def fs():
    conn = psycopg.connect(get_dsn(), autocommit=False)
    store = FeatureStore(conn)
    store.install(reset=True, commit=False)   # всё в одной транзакции
    yield store
    conn.rollback()
    conn.close()


def setup_group(fs, ttl=None):
    fs.register_group("g", "customer", {"x": "integer", "y": "double precision"}, ttl=ttl)
    fs.conn.execute("""INSERT INTO fs_data.g_offline VALUES
        (1, '2026-01-01', 10, 1.0), (1, '2026-01-05', 20, 2.0), (1, '2026-01-10', 30, 3.0),
        (2, '2026-01-03', 99, 9.0)""")
    fs.conn.execute("CREATE TABLE public.lbl (entity_id bigint, event_ts timestamptz, label int)")
    fs.conn.execute("""INSERT INTO public.lbl VALUES
        (1, '2026-01-06', 1), (1, '2026-01-01', 0), (1, '2025-12-31', 0), (2, '2026-01-04', 1)""")


def test_point_in_time_takes_latest_not_future(fs):
    setup_group(fs)
    fs.conn.execute("SELECT fs.build_training_set('g','public.lbl','public.out')")
    rows = fs.conn.execute("SELECT entity_id, event_ts::date, x FROM public.out ORDER BY 1,2").fetchall()
    got = {(r[0], str(r[1])): r[2] for r in rows}
    assert got[(1, "2026-01-06")] == 20      # значение от 01-05, а не из будущего (01-10)
    assert got[(1, "2026-01-01")] == 10      # событие в тот же момент допустимо
    assert got[(1, "2025-12-31")] is None    # до первого значения признака нет
    assert got[(2, "2026-01-04")] == 99


def test_leaky_mode_uses_future_values(fs):
    setup_group(fs)
    fs.conn.execute("SELECT fs.build_training_set('g','public.lbl','public.out',NULL,true)")
    x = fs.conn.execute("SELECT x FROM public.out WHERE entity_id=1 AND event_ts::date='2026-01-06'").fetchone()[0]
    assert x == 30                            # утечка: взято последнее значение вообще


def test_ttl_excludes_stale_values(fs):
    setup_group(fs, ttl="3 days")
    fs.conn.execute("SELECT fs.build_training_set('g','public.lbl','public.out')")
    x = fs.conn.execute("SELECT x FROM public.out WHERE entity_id=1 AND event_ts::date='2026-01-06'").fetchone()[0]
    assert x == 20                            # 01-05 моложе 3 дней
    x2 = fs.conn.execute("SELECT x FROM public.out WHERE entity_id=2").fetchone()[0]
    assert x2 == 99                           # 01-03 -> 01-04: 1 день


def test_materialize_picks_latest_and_is_idempotent(fs):
    setup_group(fs)
    assert fs.materialize("g", commit=False) == 2
    assert fs.materialize("g", commit=False) == 0           # повторный вызов ничего не меняет
    assert fs.conn.execute("SELECT x FROM fs_data.g_online WHERE entity_id=1").fetchone()[0] == 30


def test_materialize_does_not_overwrite_newer_online(fs):
    setup_group(fs)
    fs.materialize("g", commit=False)
    fs.conn.execute("UPDATE fs_data.g_online SET event_ts='2030-01-01', x=777 WHERE entity_id=1")
    fs.materialize("g", commit=False)
    assert fs.conn.execute("SELECT x FROM fs_data.g_online WHERE entity_id=1").fetchone()[0] == 777


def test_get_online_features_and_missing_entity(fs):
    setup_group(fs)
    fs.materialize("g", commit=False)
    # TTL не задан -> значение отдаётся независимо от возраста
    assert fs.get_online_features("g", 2)["x"] == 99
    assert fs.get_online_features("g", 12345) is None


def test_unsupported_type_rejected(fs):
    with pytest.raises(psycopg.errors.RaiseException):
        fs.register_group("bad", "customer", {"x": "jsonb; DROP TABLE fs.entity"})


def test_quality_report_counts_nulls(fs):
    setup_group(fs)
    fs.conn.execute("INSERT INTO fs_data.g_offline VALUES (3, '2026-01-02', NULL, 5.0)")
    rep = fs.quality_report("g").set_index("feature")
    assert rep.loc["x", "null_rows"] == 1
    assert rep.loc["x", "total_rows"] == 5
