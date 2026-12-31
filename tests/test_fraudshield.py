import numpy as np
import pandas as pd
import pytest

from fraudshield.features import FEATURES, FeatureStore, build_features
from fraudshield.model import REVIEW_COST, best_cutoff, candidates, cost, evaluate, explain
from fraudshield.reasons import describe
from fraudshield.simulate import simulate


@pytest.fixture(scope="module")
def payments():
    return simulate(n_customers=150, n_days=60, seed=1)


@pytest.fixture(scope="module")
def features(payments):
    return build_features(payments)[0]


def pay(day, **kw):
    return {"day": day, "sender": "A", "payee": "B", "payee_is_merchant": 0, "amount": 100.0,
            "is_collect": 0, "device": "D", "city": "Pune", **kw}


def test_simulation_is_repeatable_and_ordered(payments):
    pd.testing.assert_frame_equal(payments, simulate(n_customers=150, n_days=60, seed=1))
    assert payments["day"].is_monotonic_increasing
    assert 0 < payments["is_fraud"].mean() < 0.03
    assert (payments["reported"] <= payments["is_fraud"]).all()


def test_features_ignore_the_future(payments, features):
    half = len(payments) // 2
    pd.testing.assert_frame_equal(build_features(payments.iloc[:half])[0], features.iloc[:half])


def test_features_do_not_use_labels(payments, features):
    flipped = payments.assign(is_fraud=1 - payments["is_fraud"], reported=0, fraud_type="")
    pd.testing.assert_frame_equal(build_features(flipped)[0], features)


def test_feature_values():
    store = FeatureStore()
    for day in (1.0, 2.0, 2.01):
        store.update(pay(day))
    f = store.compute(pay(2.02, amount=1000.0, device="NEW", payee="C"))
    assert f["amount_vs_usual"] == pytest.approx(np.log(10))
    assert f["spend_24h_vs_usual"] == pytest.approx(np.log(12))
    assert (f["sends_1h"], f["new_device"], f["new_payee"], f["new_city"], f["history"]) == (2, 1, 1, 0, 3)
    assert f["minutes_since_last"] == pytest.approx(14.4)


def test_payee_fan_in_counts_first_time_senders_only():
    store = FeatureStore()
    for sender in ("A", "C", "C", "E"):
        store.update(pay(1.0, sender=sender))
    assert store.compute(pay(1.5, sender="Z"))["payee_new_senders_24h"] == 3
    assert store.compute(pay(3.0, sender="Z"))["payee_new_senders_24h"] == 0


def test_compute_does_not_change_history():
    store = FeatureStore()
    store.update(pay(1.0))
    first = store.compute(pay(1.1, sender="NEW", payee="NEW"))
    assert store.compute(pay(1.1, sender="NEW", payee="NEW")) == first
    assert set(store.senders) == {"A"} and set(store.payees) == {"B"}


def test_cost_and_cutoff():
    y, s = np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.2, 0.1])
    amount = np.array([1000.0, 10.0, 5.0, 10.0])
    assert cost(y, s, amount, 0.85) == 5 + REVIEW_COST
    assert evaluate(y, s, amount, 0.85)["recall"] == 0.5
    assert cost(y, s, amount, best_cutoff(y, s, amount)) == 5 + REVIEW_COST


def test_model_learns_and_explains(payments, features):
    early = payments["day"] < 40
    model = candidates()["Gradient boosting"].fit(features[early], payments.loc[early, "reported"])
    late, y = features[~early], payments.loc[~early, "is_fraud"]
    score = model.predict_proba(late)[:, 1]
    assert evaluate(y.to_numpy(), score, late["amount"].to_numpy(), 0.5)["pr_auc"] > 20 * y.mean()
    normal = features[early].median()
    assert set(explain(model, late.iloc[[int(score.argmax())]], normal).index) == set(FEATURES)
    assert np.allclose(explain(model, normal.to_frame().T, normal), 0)


def test_every_feature_has_a_sentence(features):
    for name in FEATURES:
        assert describe(name, float(features[name].max()))
