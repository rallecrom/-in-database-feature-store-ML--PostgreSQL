"""Генерация синтетических данных антифрода: транзакции, метки и история признаков."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = {
    "txn_count_7d": "integer",
    "avg_amount_7d": "double precision",
    "max_amount_7d": "double precision",
    "distinct_merchants_7d": "integer",
    "night_share_7d": "double precision",
}


def generate_transactions(n_customers: int = 1000, days: int = 37, seed: int = 42,
                          start: str | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # по умолчанию данные заканчиваются «сегодня», чтобы TTL онлайн-признаков не истёк
    t0 = (pd.Timestamp(start, tz="UTC") if start else
          pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=days))
    rows = []
    base_amount = rng.lognormal(mean=3.8, sigma=0.5, size=n_customers)   # типичный чек клиента
    rate = rng.uniform(1.5, 4.5, size=n_customers)                       # транзакций в день
    for c in range(n_customers):
        n = rng.poisson(rate[c] * days)
        ts = t0 + pd.to_timedelta(rng.uniform(0, days * 86400, n), unit="s")
        amount = rng.lognormal(np.log(base_amount[c]), 0.6, n)
        merchant = rng.integers(0, 40, n)
        rows.append(pd.DataFrame({"entity_id": c, "event_ts": ts, "amount": amount,
                                  "merchant_id": merchant}))
    tx = pd.concat(rows, ignore_index=True).sort_values("event_ts").reset_index(drop=True)
    tx.insert(0, "txn_id", np.arange(1, len(tx) + 1))

    # мошенничество: «взломанные» счета и серия крупных ночных операций
    hour = tx["event_ts"].dt.hour
    night = hour.between(0, 5)
    victims = rng.random(n_customers) < 0.06
    p = np.where(victims[tx["entity_id"]], 0.12, 0.004) * np.where(night, 2.5, 1.0)
    fraud = rng.random(len(tx)) < np.clip(p, 0, 0.9)
    tx["is_fraud"] = fraud
    tx.loc[fraud, "amount"] *= rng.uniform(3, 8, fraud.sum())
    tx.loc[fraud, "merchant_id"] = rng.integers(40, 80, fraud.sum())      # новые мерчанты
    return tx


def compute_feature_history(tx: pd.DataFrame, first_snapshot_day: int = 7) -> pd.DataFrame:
    """Ежедневные снимки признаков за окно 7 суток (на 00:00 UTC каждого дня)."""
    t0 = tx["event_ts"].min().normalize()
    last = tx["event_ts"].max().normalize()
    snaps = pd.date_range(t0 + pd.Timedelta(days=first_snapshot_day), last, freq="D")
    tx = tx.assign(is_night=tx["event_ts"].dt.hour.between(0, 5).astype(float))
    out = []
    for s in snaps:
        w = tx[(tx["event_ts"] >= s - pd.Timedelta(days=7)) & (tx["event_ts"] < s)]
        g = w.groupby("entity_id").agg(
            txn_count_7d=("amount", "size"),
            avg_amount_7d=("amount", "mean"),
            max_amount_7d=("amount", "max"),
            distinct_merchants_7d=("merchant_id", "nunique"),
            night_share_7d=("is_night", "mean"),
        ).reset_index()
        g.insert(1, "event_ts", s)
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    return df.astype({"txn_count_7d": "int64", "distinct_merchants_7d": "int64"})


def make_labels(tx: pd.DataFrame, first_snapshot_day: int = 7) -> pd.DataFrame:
    """Метки для обучения: транзакции после первого снимка признаков."""
    t0 = tx["event_ts"].min().normalize() + pd.Timedelta(days=first_snapshot_day)
    lab = tx[tx["event_ts"] >= t0][["txn_id", "entity_id", "event_ts", "amount", "is_fraud"]]
    return lab.reset_index(drop=True)


if __name__ == "__main__":
    t = generate_transactions()
    print(len(t), "транзакций, доля мошенничества:", round(t.is_fraud.mean(), 4))
    h = compute_feature_history(t)
    print(len(h), "строк истории признаков")
