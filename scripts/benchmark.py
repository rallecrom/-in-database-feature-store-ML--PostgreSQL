"""Бенчмарки: латентность online-чтения (с индексом и без) и время сборки PIT-выборки."""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fsclient import FeatureStore  # noqa: E402
from generate_data import (FEATURES, compute_feature_history,  # noqa: E402
                           generate_transactions, make_labels)

OUT = Path(__file__).resolve().parent.parent / "results"


def timeit_ms(fn, n: int) -> list[float]:
    res = []
    for _ in range(n):
        t = time.perf_counter(); fn(); res.append((time.perf_counter() - t) * 1000)
    return res


def summary(name: str, x: list[float]) -> dict:
    x = sorted(x)
    return {"test": name, "n": len(x), "mean_ms": round(statistics.mean(x), 3),
            "p50_ms": round(x[len(x) // 2], 3), "p95_ms": round(x[int(len(x) * 0.95) - 1], 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn")
    ap.add_argument("--customers", type=int, default=5000)
    a = ap.parse_args()
    fs = FeatureStore.connect(a.dsn)
    fs.install(reset=True)
    ver = fs.server_version()

    tx = generate_transactions(a.customers)
    hist, labels = compute_feature_history(tx), make_labels(tx)
    fs.register_group("txn_features", "customer", FEATURES)
    fs.ingest("txn_features", hist)
    fs.conn.execute("DROP SCHEMA IF EXISTS demo CASCADE")
    fs.conn.execute("CREATE SCHEMA demo")
    fs.conn.execute("""CREATE TABLE demo.labels (txn_id bigint, entity_id bigint,
        event_ts timestamptz, amount double precision, is_fraud boolean)""")
    fs.conn.commit()
    fs.load_table("demo.labels", labels)
    fs.materialize("txn_features")
    rows = []

    # --- online: с индексом (PK) и без ---
    cols = ", ".join(["entity_id", "event_ts"] + fs.feature_names("txn_features"))
    fs.conn.execute("DROP TABLE IF EXISTS fs_data.online_noidx")
    fs.conn.execute(f"CREATE TABLE fs_data.online_noidx AS SELECT {cols} FROM fs_data.txn_features_online")
    fs.conn.execute("ANALYZE fs_data.online_noidx; ANALYZE fs_data.txn_features_online")
    fs.conn.commit()
    rng = np.random.default_rng(1)
    ids = rng.integers(0, a.customers, 500).tolist()
    it = iter(ids * 3)
    q_idx = f"SELECT {cols} FROM fs_data.txn_features_online WHERE entity_id = %s"
    q_no = f"SELECT {cols} FROM fs_data.online_noidx WHERE entity_id = %s"
    for name, fn in [
        ("online: SQL, PK-индекс", lambda: fs.conn.execute(q_idx, (next(it),)).fetchone()),
        ("online: SQL, без индекса (seq scan)", lambda: fs.conn.execute(q_no, (next(it),)).fetchone()),
        ("online: fs.get_online_features()",
         lambda: fs.get_online_features("txn_features", next(it))),
    ]:
        it = iter(ids * 3)
        rows.append(summary(name, timeit_ms(fn, 1000)))

    # --- offline: время сборки PIT-выборки ---
    for n in (1000, 10000, len(labels)):
        fs.conn.execute("DROP TABLE IF EXISTS demo.l_sub")
        fs.conn.execute(
            "CREATE TABLE demo.l_sub AS "
            "SELECT txn_id, entity_id, event_ts, amount, is_fraud FROM demo.labels LIMIT %s", (n,))
        fs.conn.execute("DROP TABLE IF EXISTS demo.t_sub")
        t = time.perf_counter()
        fs.conn.execute("SELECT fs.build_training_set('txn_features','demo.l_sub','demo.t_sub')")
        fs.conn.commit()
        ms = (time.perf_counter() - t) * 1000
        rows.append({"test": f"PIT build_training_set, {n} меток", "n": 1,
                     "mean_ms": round(ms, 1), "p50_ms": round(ms, 1), "p95_ms": round(ms, 1)})

    df = pd.DataFrame(rows)
    df.insert(0, "postgres", ver)
    print(df.to_string(index=False))
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"benchmark_pg{ver.split('.')[0]}.csv", index=False)
    fs.close()


if __name__ == "__main__":
    main()
