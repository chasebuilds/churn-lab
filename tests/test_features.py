from datetime import date

import pytest

from churn_lab.features import (
    FEATURES,
    RECENCY_CAP,
    Event,
    build_feature_table,
    customer_features,
    is_eligible,
    label_for,
    snapshot_schedule,
)
from churn_lab.leakage import verify_point_in_time
from churn_lab.util import add_days

SNAP = date(2024, 3, 1)
SIGNUP = date(2023, 12, 1)


def ev(d, kind, value=1.0):
    return Event(date.fromisoformat(d).toordinal(), kind, value)


HAND_EVENTS = [
    ev("2023-12-31", "login", 7),  # before both windows
    ev("2024-01-01", "login", 5),  # snapshot - 60: first day of the prior window
    ev("2024-01-30", "login", 4),  # prior window
    ev("2024-01-31", "login", 3),  # snapshot - 30: first day of the recent window
    ev("2024-02-29", "login", 2),  # day before the snapshot (leap year)
    ev("2024-01-15", "support_ticket"),
    ev("2024-02-15", "support_ticket"),
    ev("2023-12-20", "payment_failed", 20),
    ev("2024-02-01", "payment_failed", 20),
    ev("2024-02-01", "payment_ok", 20),
]
FUTURE = [
    ev("2024-03-01", "login", 100),  # on the snapshot date: not visible at 00:00
    ev("2024-03-02", "payment_failed", 20),
    ev("2024-03-05", "support_ticket"),
    ev("2024-03-20", "cancellation"),
]


def test_hand_computed_features():
    f = customer_features(HAND_EVENTS, SNAP, SIGNUP, "basic")
    assert f["logins_30d"] == 5
    assert f["logins_prev_30d"] == 9
    assert f["usage_trend"] == pytest.approx((5 - 9) / 15)
    assert f["days_since_last_login"] == 1
    assert f["tickets_30d"] == 1 and f["tickets_60d"] == 2
    assert f["days_since_last_ticket"] == 15
    assert f["failed_payments_60d"] == 1
    assert f["tenure_months"] == pytest.approx(91 / 30)
    assert f["plan_basic"] == 1 and f["plan_enterprise"] == 0
    assert list(f) == FEATURES


def test_future_events_never_change_features():
    before = customer_features(HAND_EVENTS, SNAP, SIGNUP, "basic")
    after = customer_features(HAND_EVENTS + FUTURE, SNAP, SIGNUP, "basic")
    assert before == after


def test_event_on_snapshot_date_is_excluded_but_day_before_is_not():
    on = customer_features([ev("2024-03-01", "login", 3)], SNAP, SIGNUP, "pro")
    before = customer_features([ev("2024-02-29", "login", 3)], SNAP, SIGNUP, "pro")
    assert on["logins_30d"] == 0 and before["logins_30d"] == 3


def test_no_events_gives_capped_recency_and_flat_trend():
    f = customer_features([], SNAP, SIGNUP, "enterprise")
    assert f["days_since_last_login"] == RECENCY_CAP and f["days_since_last_ticket"] == RECENCY_CAP
    assert f["usage_trend"] == 0 and f["plan_enterprise"] == 1 and f["plan_basic"] == 0


def test_recency_is_capped():
    f = customer_features([ev("2023-06-01", "login")], SNAP, SIGNUP, "pro")
    assert f["days_since_last_login"] == RECENCY_CAP


def test_label_window_boundaries():
    assert label_for(SNAP, SNAP, 30) == 1
    assert label_for(SNAP, add_days(SNAP, 29), 30) == 1
    assert label_for(SNAP, add_days(SNAP, 30), 30) == 0
    assert label_for(SNAP, None, 30) == 0


def test_eligibility():
    assert not is_eligible(SNAP, add_days(SNAP, -59), None)
    assert is_eligible(SNAP, add_days(SNAP, -60), None)
    assert not is_eligible(SNAP, SIGNUP, add_days(SNAP, -1))
    assert is_eligible(SNAP, SIGNUP, SNAP)


def _cust(cid, signup, churn="", plan="pro", **extra):
    return {"customer_id": cid, "signup_date": signup, "plan": plan, "churn_date": churn, **extra}


def test_build_table_filters_population_and_labels():
    customers = [
        _cust("A", "2023-12-01"),
        _cust("B", "2023-12-01", churn="2024-03-10"),
        _cust("C", "2023-12-01", churn="2024-02-10"),  # already gone
        _cust("D", "2024-02-01"),  # too new
    ]
    events = [{"customer_id": "A", "date": "2024-02-20", "event_type": "login", "value": "2"},
              {"customer_id": "B", "date": "2024-03-05", "event_type": "login", "value": "9"}]
    rows = build_feature_table(customers, events, [SNAP])
    assert [(r["customer_id"], r["label"]) for r in rows] == [("A", 0), ("B", 1)]
    assert rows[0]["logins_30d"] == 2 and rows[1]["logins_30d"] == 0


def test_build_table_extra_columns_and_order():
    customers = [_cust("A", "2023-10-01", region="north")]
    rows = build_feature_table(customers, [], [date(2024, 2, 1), date(2024, 1, 1)], extra_columns=["region"])
    assert [r["snapshot_date"] for r in rows] == ["2024-01-01", "2024-02-01"]
    assert rows[0]["region"] == "north"


def test_snapshot_schedule():
    assert snapshot_schedule(date(2024, 1, 1), 30, 3) == [date(2024, 1, 1), date(2024, 1, 31), date(2024, 3, 1)]


def test_generated_table_is_point_in_time(small_data):
    rows = small_data["rows"]
    pit = verify_point_in_time(rows, small_data["customers"], small_data["events"], FEATURES, sample=len(rows))
    assert pit["checked_rows"] == len(rows) and pit["mismatches"] == 0


def test_point_in_time_check_catches_a_leaky_builder(small_data):
    # a buggy builder that computes features as of the end of the label window
    leaky = []
    for r in small_data["rows"][:200]:
        snap = date.fromisoformat(r["snapshot_date"])
        bad = build_feature_table([c for c in small_data["customers"] if c["customer_id"] == r["customer_id"]],
                                  [e for e in small_data["events"] if e["customer_id"] == r["customer_id"]],
                                  [add_days(snap, 30)], min_tenure=0)
        if bad:
            leaky.append({**bad[0], "snapshot_date": r["snapshot_date"], "label": r["label"]})
    pit = verify_point_in_time(leaky, small_data["customers"], small_data["events"], FEATURES, sample=len(leaky))
    assert pit["status"] == "fail" and pit["mismatches"] > 0
