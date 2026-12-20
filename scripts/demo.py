"""Пошаговая демонстрация feature store: для видео и скриншотов.

Запуск:  python scripts/demo.py [--dsn "host=... dbname=featurestore user=... password=..."]
Ключ --pause останавливает демонстрацию после каждого шага (нажмите Enter) — удобно для записи видео.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fsclient import FeatureStore  # noqa: E402
from generate_data import (FEATURES, compute_feature_history,  # noqa: E402
                           generate_transactions, make_labels)
from run_pipeline import evaluate, model_matrix  # noqa: E402

GROUP = "txn_features"
PAUSE = False


def step(n: int, title: str) -> None:
    print(f"\n{'=' * 8} Шаг {n}. {title} {'=' * 8}")


def show(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> None:
    print(df.to_string(index=False, float_format=lambda v: floatfmt.format(v)))


def wait() -> None:
    if PAUSE:
        input("\n[Enter — продолжить] ")


def main() -> None:
    global PAUSE
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn")
    ap.add_argument("--customers", type=int, default=300)
    ap.add_argument("--pause", action="store_true")
    a = ap.parse_args()
    PAUSE = a.pause

    fs = FeatureStore.connect(a.dsn)
    print("PostgreSQL", fs.server_version())
    fs.install(reset=True)

    # ---------------------------------------------------------------- 1
    step(1, "Данные и регистрация группы признаков")
    tx = generate_transactions(a.customers)
    hist, labels = compute_feature_history(tx), make_labels(tx)
    print(f"Транзакций: {len(tx)}, снимков признаков: {len(hist)}, "
          f"доля мошенничества: {tx.is_fraud.mean():.2%}")
    fs.register_group(GROUP, "customer", FEATURES, ttl="10 days",
                      description="Агрегаты по транзакциям клиента за 7 суток")
    fs.ingest(GROUP, hist)
    fs.conn.execute("DROP SCHEMA IF EXISTS demo CASCADE")
    fs.conn.execute("CREATE SCHEMA demo")
    fs.conn.execute("""CREATE TABLE demo.labels (txn_id bigint, entity_id bigint,
        event_ts timestamptz, amount double precision, is_fraud boolean)""")
    fs.conn.commit()
    fs.load_table("demo.labels", labels)
    print("\nМетаданные (fs.feature_group):")
    show(fs.query_df("SELECT group_name, entity_name, ttl, version FROM fs.feature_group"))
    print("\nПризнаки (fs.feature_definition):")
    show(fs.query_df("""SELECT feature_name, dtype FROM fs.feature_definition
                        ORDER BY feature_id"""))
    wait()

    # ---------------------------------------------------------------- 2
    step(2, "Контроль качества данных")
    show(fs.quality_report(GROUP))
    wait()

    # ---------------------------------------------------------------- 3
    step(3, "Обучающая выборка: point-in-time против «наивного» соединения")
    feats = fs.feature_names(GROUP)
    pit = fs.build_training_set(GROUP, "demo.labels", "demo.train_pit")
    leaky = fs.build_training_set(GROUP, "demo.labels", "demo.train_leaky", leaky=True)
    print(f"Строк в выборке: {len(pit)}; без значений признака (нет подходящего "
          f"значения или оно старше TTL): {int(pit[feats].isna().any(axis=1).sum())}")
    print("\nОперации, для которых «наивное» соединение подставило значение из будущего "
          "(max_amount_7d):")
    show(fs.query_df("""
        SELECT p.txn_id, p.entity_id, p.event_ts::date AS day,
               round(p.max_amount_7d::numeric, 1) AS pit_max,
               round(l.max_amount_7d::numeric, 1) AS leaky_max
        FROM demo.train_pit p JOIN demo.train_leaky l USING (txn_id)
        WHERE p.max_amount_7d IS DISTINCT FROM l.max_amount_7d
        ORDER BY p.event_ts LIMIT 8"""))
    wait()

    # ---------------------------------------------------------------- 4
    step(4, "Обучение модели на выборке из feature store")
    pit = pit.dropna(subset=feats)
    split_ts = labels["event_ts"].quantile(0.7)
    r = evaluate(pit, feats, split_ts)
    r_leak = evaluate(leaky.dropna(subset=feats), feats, split_ts)
    print(f"PIT:   ROC-AUC = {r['roc_auc']:.3f}, PR-AUC = {r['pr_auc']:.3f}")
    print(f"Leaky: ROC-AUC = {r_leak['roc_auc']:.3f}, PR-AUC = {r_leak['pr_auc']:.3f}"
          "  (оценка получена на данных с утечкой)")
    wait()

    # ---------------------------------------------------------------- 5
    step(5, "Материализация и online-чтение")
    print("Материализовано сущностей:", fs.materialize(GROUP))
    print("Повторный вызов (ничего не должно измениться):", fs.materialize(GROUP))
    entity_id = 5
    f = fs.get_online_features(GROUP, entity_id)
    print(f"\nfs.get_online_features('{GROUP}', {entity_id}):")
    print(f)
    print("\nНеизвестная сущность ->", fs.get_online_features(GROUP, 10 ** 9))
    wait()

    # ---------------------------------------------------------------- 6
    step(6, "Онлайн-предсказание")
    avg = f["avg_amount_7d"]
    for label, amount in [("обычная операция", avg), ("подозрительная (8 x средний чек)", avg * 8)]:
        row = pd.DataFrame([{"amount": amount, **{k: f[k] for k in feats}}])
        proba = r["model"].predict_proba(model_matrix(row, feats))[0, 1]
        print(f"Клиент {entity_id}, {label}, сумма {amount:.1f}: вероятность фрода = {proba:.3f}")

    print("\nЖурнал операций (fs.operation_log):")
    show(fs.query_df("""SELECT operation, rows_affected, round(duration_ms, 1) AS ms
                        FROM fs.operation_log ORDER BY op_id"""))
    fs.close()


if __name__ == "__main__":
    main()
