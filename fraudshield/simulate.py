"""Simulate UPI payments with realistic fraud and realistic look-alikes.

Real UPI fraud data is not public, so everything here is synthetic. To keep the
problem honest, normal customers also do things that look suspicious: they buy
new phones, travel, pay deposits to strangers and split bills in bursts. Some
frauds deliberately look ordinary, and some are never reported.
"""

import numpy as np
import pandas as pd

START = pd.Timestamp("2026-08-01")
CITIES = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Pune", "Kolkata", "Jaipur"]
UPI_LIMIT = 100_000
FRAUD_TYPES = ["account_takeover", "collect_scam", "impersonation", "low_and_slow"]
UNREPORTED_RATE = 0.10

COLUMNS = ["day", "sender", "payee", "payee_is_merchant", "amount", "is_collect",
           "device", "city", "is_fraud", "fraud_type"]


def _hour(rng, centre, n):
    return np.clip(rng.normal(centre, 3.2, n), 0, 23.99) / 24


def simulate(n_customers=1500, n_days=120, seed=7):
    """Return payments sorted by time, one row each."""
    rng = np.random.default_rng(seed)
    n_merchants = 400
    popularity = rng.pareto(1.2, n_merchants) + 0.05
    # A third of merchants open during the simulation, so "new payee account" is not proof of fraud.
    opens = np.where(rng.random(n_merchants) < 0.33, rng.uniform(0, n_days, n_merchants), -1)
    n_mules = max(20, n_customers // 20)
    mule_start = rng.uniform(0, n_days, n_mules)

    rows = []
    for c in range(n_customers):
        sender = f"C{c:04d}"
        home = CITIES[rng.integers(len(CITIES))]
        mean_log = rng.normal(5.7, 0.7)  # a typical payment is about Rs 300
        centre = rng.normal(15.5, 2.5)
        friends = rng.choice(n_customers, 8, replace=False)
        shops = rng.choice(n_merchants, 12, p=popularity / popularity.sum(), replace=False)
        new_phone = rng.uniform(0, n_days) if rng.random() < 0.3 else np.inf
        trip = rng.uniform(0, n_days) if rng.random() < 0.4 else np.inf

        def add(day, payee, merchant, amount, collect=0, device=None, city=None, fraud=""):
            if not 0 <= day < n_days:
                return
            own = f"{sender}-D{int(day >= new_phone)}"
            here = CITIES[(CITIES.index(home) + 3) % len(CITIES)] if trip <= day < trip + 5 else home
            rows.append((day, sender, payee, merchant, round(float(np.clip(amount, 1, UPI_LIMIT)), 2),
                         collect, device or own, city or here, int(bool(fraud)), fraud))

        # --- normal behaviour ---
        n = rng.poisson(rng.gamma(3, 0.3) * n_days)
        days = np.floor(rng.uniform(0, n_days, n)) + _hour(rng, centre, n)
        for day in days:
            u = rng.random()
            if u < 0.62:
                m = rng.choice(shops)
                if day < opens[m]:
                    m = int(np.argmin(opens))
                payee, merchant = f"M{m:03d}", 1
            elif u < 0.92:
                payee, merchant = f"C{rng.choice(friends):04d}", 0
            elif u < 0.97:  # someone new
                payee, merchant = f"C{rng.integers(n_customers):04d}", 0
            else:  # a stall or driver never seen before
                payee, merchant = f"N{rng.integers(10**7):07d}", int(rng.random() < 0.5)
            add(day, payee, merchant, np.exp(rng.normal(mean_log, 0.9)), int(rng.random() < 0.05))

        for _ in range(rng.poisson(n_days / 40)):  # deposits, repairs, large one-off purchases
            add(np.floor(rng.uniform(0, n_days)) + _hour(rng, centre, 1)[0],
                f"N{rng.integers(10**7):07d}", 0, np.exp(rng.normal(mean_log + 2.6, 0.7)))
        for _ in range(rng.poisson(n_days / 60)):  # bill splitting, a quick burst
            day = np.floor(rng.uniform(0, n_days)) + _hour(rng, 20, 1)[0]
            for k in range(rng.integers(3, 6)):
                add(day + k * rng.uniform(0.001, 0.006), f"C{rng.integers(n_customers):04d}", 0,
                    np.exp(rng.normal(mean_log + 0.4, 0.3)), int(rng.random() < 0.3))

        # --- fraud against this customer ---
        if rng.random() < 0.22:
            day = rng.uniform(3, n_days)
            kind = FRAUD_TYPES[rng.choice(4, p=[0.35, 0.3, 0.2, 0.15])]
            active = np.flatnonzero((mule_start <= day) & (day < mule_start + 12))
            if len(active) and rng.random() < 0.7:
                mule = f"X{rng.choice(active):03d}"
            else:  # a rented account belonging to an ordinary person, with normal history
                mule = f"C{rng.integers(n_customers):04d}"
            thief = f"{sender}-T"
            if kind == "account_takeover":
                far = CITIES[rng.integers(len(CITIES))] if rng.random() < 0.5 else None
                for k in range(rng.integers(2, 8)):
                    add(day + k * rng.uniform(0.001, 0.01), mule, 0,
                        np.exp(rng.normal(mean_log + 1.8, 0.7)), device=thief, city=far, fraud=kind)
            elif kind == "collect_scam":
                for k in range(rng.integers(1, 3)):
                    add(day + k * 0.01, mule, 0, np.exp(rng.normal(mean_log + 1.4, 0.8)), 1, fraud=kind)
            elif kind == "impersonation":
                for k in range(rng.integers(1, 4)):
                    add(day + k * rng.uniform(0.02, 0.1), mule, 0,
                        np.exp(rng.normal(mean_log + 3.0, 0.6)), fraud=kind)
            else:
                for k in range(rng.integers(3, 7)):
                    add(day + k * rng.uniform(0.5, 1.5), mule, 0,
                        np.exp(rng.normal(mean_log + 0.3, 0.5)), device=thief, fraud=kind)

    df = pd.DataFrame(rows, columns=COLUMNS).sort_values("day", kind="stable").reset_index(drop=True)
    # Models only ever train on what was reported; evaluation uses the truth.
    df["reported"] = df["is_fraud"] * (rng.random(len(df)) >= UNREPORTED_RATE)
    df["ts"] = START + pd.to_timedelta((df["day"] * 86400).round(), unit="s")
    return df
