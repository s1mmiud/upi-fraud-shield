"""Fraud models, the alert cutoff and per-payment explanations."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES

REVIEW_COST = 50  # assumed rupees per alert: analyst time plus customer friction


def rule_score(X):
    """The baseline to beat: points for the red flags a rules engine would use."""
    return ((X["amount_vs_usual"] > 1.5).astype(float) + X["new_payee"] + 2 * X["new_device"]
            + X["new_city"] + X["is_collect"] + (X["sends_1h"] >= 3)
            + ((X["hour"] < 6) | (X["hour"] >= 23)))


def candidates():
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Gradient boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=5.0, early_stopping=False, random_state=7),
    }


def cost(y, score, amount, cutoff):
    """Rupees lost to missed fraud plus the cost of handling every alert."""
    alert = score >= cutoff
    return float(amount[(y == 1) & ~alert].sum() + REVIEW_COST * alert.sum())


def best_cutoff(y, score, amount):
    grid = np.unique(np.quantile(score, np.linspace(0.9, 1, 400)))
    return float(min(grid, key=lambda c: cost(y, score, amount, c)))


def evaluate(y, score, amount, cutoff):
    alert, fraud = score >= cutoff, y == 1
    caught = (alert & fraud).sum()
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "precision": float(caught / max(alert.sum(), 1)),
        "recall": float(caught / fraud.sum()),
        "value_recall": float(amount[alert & fraud].sum() / amount[fraud].sum()),
        "false_alarm_rate": float((alert & ~fraud).sum() / (~fraud).sum()),
        "alerts": int(alert.sum()),
        "cost": cost(y, score, amount, cutoff),
    }


def _log_odds(model, X):
    p = np.clip(model.predict_proba(X)[:, 1], 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def explain(model, x, normal):
    """Change in log-odds when each feature is swapped for its normal value.

    `x` is one row of features and `normal` a Series of typical values.
    Positive means the feature raised the risk. These are one-at-a-time swaps,
    so they need not add up to the total score.
    """
    names = list(FEATURES)
    rows = pd.concat([x[names]] * (len(names) + 1), ignore_index=True).astype(float)
    for i, name in enumerate(names):
        rows.loc[i + 1, name] = normal[name]
    z = _log_odds(model, rows)
    return pd.Series(z[0] - z[1:], index=names).sort_values(ascending=False)
