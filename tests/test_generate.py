import random

import pytest

from churn_lab.features import FEATURES
from churn_lab.generate import INTERCEPT, POST_OUTCOME_EVENTS, TRAP_COLUMNS, TRUE_COEFS, generate, poisson, true_logit


def test_same_seed_same_data():
    a = generate(60, 6, seed=9)
    b = generate(60, 6, seed=9)
    assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]


def test_different_seed_different_data():
    assert generate(60, 6, seed=1)[0] != generate(60, 6, seed=2)[0]


def test_truth_documents_the_process(small_data):
    t = small_data["truth"]
    assert t["intercept"] == INTERCEPT and t["coefficients"] == TRUE_COEFS
    assert set(TRUE_COEFS) <= set(FEATURES)
    assert t["trap_columns"] == TRAP_COLUMNS and t["post_outcome_event_types"] == POST_OUTCOME_EVENTS
    assert len(t["snapshots"]) == t["periods"] == 8


def test_trap_columns_are_post_outcome(small_data):
    for c in small_data["customers"]:
        churned = bool(c["churn_date"])
        assert bool(c["cancellation_reason"]) == churned
        if not churned:
            assert c["winback_emails_sent"] == "0"
        if churned:
            assert c["last_activity_date"] == c["churn_date"]


def test_post_outcome_events_follow_churn(small_data):
    churn = {c["customer_id"]: c["churn_date"] for c in small_data["customers"]}
    for e in small_data["events"]:
        if e["event_type"] in POST_OUTCOME_EVENTS:
            assert churn[e["customer_id"]] and e["date"] >= churn[e["customer_id"]]


def test_no_regular_events_after_churn(small_data):
    churn = {c["customer_id"]: c["churn_date"] for c in small_data["customers"] if c["churn_date"]}
    for e in small_data["events"]:
        if e["customer_id"] in churn and e["event_type"] not in POST_OUTCOME_EVENTS:
            assert e["date"] < churn[e["customer_id"]]


def test_monthly_churn_rate_is_plausible(small_data):
    rows = small_data["rows"]
    rate = sum(r["label"] for r in rows) / len(rows)
    assert 0.03 < rate < 0.2


def test_true_logit_matches_formula():
    feats = {f: 1.0 for f in FEATURES}
    assert true_logit(feats) == pytest.approx(INTERCEPT + sum(TRUE_COEFS.values()))


def test_too_few_periods_rejected():
    with pytest.raises(ValueError):
        generate(10, 3)


def test_poisson_mean():
    rng = random.Random(0)
    draws = [poisson(rng, 1.7) for _ in range(20000)]
    assert sum(draws) / len(draws) == pytest.approx(1.7, abs=0.05)
    assert poisson(rng, 0) == 0
