"""Simulate payments, train the models, evaluate on the final weeks, save artifacts.

Run: python train.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score

from fraudshield.features import build_features
from fraudshield.model import best_cutoff, candidates, evaluate, rule_score
from fraudshield.simulate import simulate

OUT = Path(__file__).parent / "artifacts"
# Days 0-14 only build up history. Then train, choose and test, strictly in time order.
WARMUP, TRAIN_END, VALID_END = 15, 75, 95


def bootstrap(payments, y, score, amount, cutoff, n=300, seed=7):
    """95% intervals, resampling whole customers because one fraud is several payments."""
    rng = np.random.default_rng(seed)
    groups = list(payments.groupby("sender").indices.values())
    runs = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        m = evaluate(y[idx], score[idx], amount[idx], cutoff)
        runs.append([m["pr_auc"], m["precision"], m["recall"], m["value_recall"]])
    low, high = np.percentile(runs, [2.5, 97.5], axis=0)
    return {k: [float(a), float(b)] for k, a, b in
            zip(["pr_auc", "precision", "recall", "value_recall"], low, high)}


def main():
    payments = simulate()
    X, store = build_features(payments)
    day = payments["day"]
    train = (day >= WARMUP) & (day < TRAIN_END)
    valid = (day >= TRAIN_END) & (day < VALID_END)
    test = day >= VALID_END
    reported, truth, amount = (payments[c].to_numpy() for c in ["reported", "is_fraud", "amount"])

    scores = {"Rules baseline": rule_score(X).to_numpy(dtype=float)}
    models = candidates()
    for name, model in models.items():
        model.fit(X[train], reported[train])
        scores[name] = model.predict_proba(X)[:, 1]

    # The model and cutoffs are chosen on validation. Test is only used to report.
    results = {}
    for name, s in scores.items():
        cutoff = best_cutoff(reported[valid], s[valid], amount[valid])
        results[name] = {"cutoff": cutoff,
                         "valid_pr_auc": float(average_precision_score(reported[valid], s[valid])),
                         "test": evaluate(truth[test], s[test], amount[test], cutoff)}
    chosen = max(models, key=lambda m: results[m]["valid_pr_auc"])
    cutoff = results[chosen]["cutoff"]

    held = payments[test].copy()
    held["score"] = scores[chosen][test]
    frauds = held[held["is_fraud"] == 1]
    by_type = frauds.assign(caught=frauds["score"] >= cutoff).groupby("fraud_type")["caught"].agg(["mean", "size"])

    report = {
        "chosen": chosen, "cutoff": cutoff, "results": results,
        "intervals": bootstrap(held, truth[test], scores[chosen][test], amount[test], cutoff),
        "recall_by_type": {k: {"recall": float(r["mean"]), "payments": int(r["size"])}
                           for k, r in by_type.iterrows()},
        "payments": len(payments), "test_payments": int(test.sum()), "test_frauds": len(frauds),
        "test_fraud_customers": int(frauds["sender"].nunique()),
        "test_fraud_value": float(frauds["amount"].sum()),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    joblib.dump({"model": models[chosen], "store": store, "held": held, "held_features": X[test],
                 "normal": X[train & (reported == 0)].median(), "end_day": float(day.max())},
                OUT / "bundle.joblib")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
