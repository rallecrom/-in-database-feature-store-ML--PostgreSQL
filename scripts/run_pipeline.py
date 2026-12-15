"""Сквозной пример: данные -> feature store -> обучающая выборка -> модель -> онлайн-предсказание.

Запуск:  python scripts/run_pipeline.py [--dsn postgresql://...] [--customers 1000]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fsclient import FeatureStore  # noqa: E402
from generate_data import (FEATURES, compute_feature_history,  # noqa: E402
                           generate_transactions, make_labels)

GROUP = "txn_features"


def model_matrix(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    X = df[["amount"] + feats].copy()
    X["amount_to_avg"] = X["amount"] / X["avg_amount_7d"].clip(lower=1e-6)   # отношение к норме клиента
    return X.fillna(0)


def evaluate(train: pd.DataFrame, feats: list[str], split_ts) -> dict:
    tr, te = train[train.event_ts < split_ts], train[train.event_ts >= split_ts]
    clf = GradientBoostingClassifier(random_state=0)
    clf.fit(model_matrix(tr, feats), tr["is_fraud"].astype(int))
    p = clf.predict_proba(model_matrix(te, feats))[:, 1]
    y = te["is_fraud"].astype(int)
    return {"model": clf, "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p), "n_test": len(te)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn")
    ap.add_argument("--customers", type=int, default=1000)
    a = ap.parse_args()

    fs = FeatureStore.connect(a.dsn)
    print("PostgreSQL", fs.server_version())
    fs.install(reset=True)

    print("1. Генерация данных")
    tx = generate_transactions(a.customers)
    hist, labels = compute_feature_history(tx), make_labels(tx)
    print(f"   транзакций: {len(tx)}, снимков признаков: {len(hist)}, "
          f"доля мошенничества: {tx.is_fraud.mean():.3%}")

    print("2. Регистрация группы признаков и загрузка истории")
    fs.register_group(GROUP, "customer", FEATURES, ttl="10 days",
                      description="Агрегаты по транзакциям клиента за 7 суток")
    fs.ingest(GROUP, hist)
    fs.conn.execute("DROP SCHEMA IF EXISTS demo CASCADE")
    fs.conn.execute("CREATE SCHEMA demo")
    fs.conn.execute("""CREATE TABLE demo.labels (txn_id bigint, entity_id bigint,
        event_ts timestamptz, amount double precision, is_fraud boolean)""")
    fs.conn.commit()
    fs.load_table("demo.labels", labels)
    print(fs.quality_report(GROUP).to_string(index=False))

    print("3. Обучающие выборки: point-in-time и «наивная» (с утечкой)")
    feats = fs.feature_names(GROUP)
    pit = fs.build_training_set(GROUP, "demo.labels", "demo.train_pit")
    leaky = fs.build_training_set(GROUP, "demo.labels", "demo.train_leaky", leaky=True)
    pit = pit.dropna(subset=feats)
    split_ts = labels["event_ts"].quantile(0.7)

    r_pit = evaluate(pit, feats, split_ts)
    r_leak = evaluate(leaky.dropna(subset=feats), feats, split_ts)
    print(f"   PIT:   ROC-AUC={r_pit['roc_auc']:.3f}  PR-AUC={r_pit['pr_auc']:.3f}")
    print(f"   Leaky: ROC-AUC={r_leak['roc_auc']:.3f}  PR-AUC={r_leak['pr_auc']:.3f}  "
          "(завышено из-за утечки из будущего)")

    print("4. Материализация online и предсказание")
    n = fs.materialize(GROUP)
    print(f"   материализовано сущностей: {n}")
    entity_id, amount = 5, 900.0
    f = fs.get_online_features(GROUP, entity_id)
    if f is None:
        print("   признаки не найдены или устарели (TTL)")
    else:
        row = pd.DataFrame([{"amount": amount, **{k: f[k] for k in feats}}])
        proba = r_pit["model"].predict_proba(model_matrix(row, feats))[0, 1]
        print(f"   клиент {entity_id}, сумма {amount}: вероятность фрода = {proba:.3f}")
    fs.close()


if __name__ == "__main__":
    main()
