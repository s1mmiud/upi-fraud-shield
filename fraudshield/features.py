"""Behavioural features, computed one payment at a time.

The same class builds the training data and scores live payments, so the model
sees identical features in both places. `compute` reads history and `update`
adds to it, which means a payment can never influence its own features.
"""

import math
from collections import deque

import pandas as pd

FEATURES = {
    "amount": "Payment amount",
    "amount_vs_usual": "Amount vs usual",
    "spend_24h_vs_usual": "24-hour total vs usual",
    "sends_1h": "Payments in last hour",
    "minutes_since_last": "Time since last payment",
    "hour": "Time of day",
    "same_hour_share": "Usual hour or not",
    "new_payee": "New payee",
    "new_device": "New phone",
    "device_age_days": "Age of phone",
    "new_city": "New city",
    "is_collect": "Collect request",
    "payee_is_merchant": "Merchant or person",
    "payee_age_days": "Age of payee",
    "payee_new_senders_24h": "New senders to payee",
    "history": "Customer history",
}
HOUR, DAY = 1 / 24, 1.0


class FeatureStore:
    def __init__(self):
        self.senders, self.payees = {}, {}

    def compute(self, p):
        """Features for payment `p` (a dict) using only earlier payments."""
        day, amount = p["day"], p["amount"]
        s = self.senders.get(p["sender"])
        r = self.payees.get(p["payee"])
        f = dict.fromkeys(FEATURES, 0.0)
        f.update(amount=amount, hour=(day % 1) * 24, is_collect=p["is_collect"],
                 payee_is_merchant=p["payee_is_merchant"], new_payee=1.0,
                 minutes_since_last=30 * 1440.0)
        if s:
            usual = s["log_sum"] / s["n"]
            recent = [(d, a) for d, a in s["recent"] if day - d <= DAY]
            hour = int((day % 1) * 24)
            f.update(
                amount_vs_usual=math.log(amount) - usual,
                spend_24h_vs_usual=math.log(amount + sum(a for _, a in recent)) - usual,
                sends_1h=sum(day - d <= HOUR for d, _ in recent),
                minutes_since_last=min((day - s["last"]) * 1440, 30 * 1440),
                same_hour_share=sum(s["hours"][(hour + k) % 24] for k in (-1, 0, 1)) / s["n"],
                new_payee=float(p["payee"] not in s["payees"]),
                new_device=float(p["device"] not in s["devices"]),
                device_age_days=day - s["devices"].get(p["device"], day),
                new_city=float(p["city"] not in s["cities"]),
                history=s["n"],
            )
        if r:
            f["payee_age_days"] = day - r["first"]
            f["payee_new_senders_24h"] = sum(day - d <= DAY for d in r["new_senders"])
        return f

    def update(self, p):
        day = p["day"]
        s = self.senders.setdefault(p["sender"], {
            "n": 0, "log_sum": 0.0, "last": day, "recent": deque(), "hours": [0] * 24,
            "payees": set(), "devices": {}, "cities": set()})
        r = self.payees.setdefault(p["payee"], {"first": day, "new_senders": deque()})
        if p["payee"] not in s["payees"]:
            r["new_senders"].append(day)
        while r["new_senders"] and day - r["new_senders"][0] > DAY:
            r["new_senders"].popleft()
        s["n"] += 1
        s["log_sum"] += math.log(p["amount"])
        s["last"] = day
        s["hours"][int((day % 1) * 24)] += 1
        s["payees"].add(p["payee"])
        s["devices"].setdefault(p["device"], day)
        s["cities"].add(p["city"])
        s["recent"].append((day, p["amount"]))
        while day - s["recent"][0][0] > DAY:
            s["recent"].popleft()


def build_features(payments):
    """Replay payments in time order. Returns (features, store after the last one)."""
    store, out = FeatureStore(), []
    for p in payments.to_dict("records"):
        out.append(store.compute(p))
        store.update(p)
    return pd.DataFrame(out, index=payments.index, columns=list(FEATURES)), store
