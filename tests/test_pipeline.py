import json

import pytest

from churn_lab.features import FEATURES
from churn_lab.generate import TRUE_COEFS
from churn_lab.metrics import brier
from churn_lab.pipeline import Bundle, compare, default_features, default_test_from, evaluate, matrix, time_split, train


def test_default_test_from_is_third_last(small_data):
    snaps = sorted({r["snapshot_date"] for r in small_data["rows"]})
    assert default_test_from(small_data["rows"]) == snaps[-3]


def test_time_split_is_disjoint_and_ordered(small_data):
    cut = default_test_from(small_data["rows"])
    tr, te = time_split(small_data["rows"], cut)
    assert max(r["snapshot_date"] for r in tr) < min(r["snapshot_date"] for r in te)
    assert len(tr) + len(te) == len(small_data["rows"])
    with pytest.raises(ValueError):
        time_split(small_data["rows"], "2999-01-01")


def test_too_few_snapshots_rejected(small_data):
    rows = [r for r in small_data["rows"] if r["snapshot_date"] <= small_data["truth"]["snapshots"][2]]
    with pytest.raises(ValueError):
        default_test_from(rows)


def test_calibration_snapshot_is_held_out(small_data):
    b = train(small_data["rows"], "lr", "platt")
    assert b.calibration_snapshot not in b.fit_snapshots
    assert b.calibration_snapshot < b.test_from
    assert max(b.fit_snapshots) < b.calibration_snapshot


def test_no_calibration_uses_all_training_snapshots(small_data):
    b = train(small_data["rows"], "lr", "none")
    assert b.calibration_snapshot is None
    assert len(b.fit_snapshots) == len({r["snapshot_date"] for r in small_data["rows"]}) - 3


def test_default_features(small_data):
    assert default_features(small_data["rows"]) == FEATURES
    assert default_features([{"customer_id": "a", "snapshot_date": "x", "label": 0, "z": "1.5", "s": "text"}]) == ["z"]


def test_evaluate_report_shape(small_data):
    b = train(small_data["rows"], "lr", "platt")
    ev = evaluate(b, small_data["rows"], truth=small_data["truth"])
    assert 0.5 < ev["calibrated"]["roc_auc"] <= 1
    assert len(ev["deciles"]) == 10 and ev["deciles"][-1]["cum_gain"] == pytest.approx(1.0)
    assert ev["threshold"]["chosen"] == pytest.approx(1 / 6)
    assert {c["feature"] for c in ev["coefficients"]} == set(FEATURES)
    assert ev["intercept"]["true"] == small_data["truth"]["intercept"]
    assert ev["roc"][0] == [0.0, 0.0] and ev["roc"][-1] == [1.0, 1.0]


def test_models_beat_constant_on_test(small_data):
    rows = small_data["rows"]
    bundles = {name: train(rows, kind, cal, seed=1, n_rounds=40) for name, kind, cal in
               [("const", "constant", "none"), ("lr", "lr", "platt"), ("gbm", "gbm", "platt")]}
    res = {r["model"]: r for r in compare(rows, bundles)}
    assert res["const"]["roc_auc"] == 0.5
    assert res["lr"]["log_loss"] < res["const"]["log_loss"]
    assert res["gbm"]["log_loss"] < res["const"]["log_loss"]
    assert res["lr"]["top_decile_lift"] > 2


def test_bundle_round_trip(small_data):
    rows = small_data["rows"]
    for kind, cal in (("lr", "isotonic"), ("gbm", "platt")):
        b = train(rows, kind, cal, n_rounds=20)
        back = Bundle.from_dict(json.loads(json.dumps(b.to_dict())))
        assert back.predict(rows[:25]) == pytest.approx(b.predict(rows[:25]))


def test_training_is_deterministic(small_data):
    a = train(small_data["rows"], "gbm", "platt", seed=3, n_rounds=20)
    b = train(small_data["rows"], "gbm", "platt", seed=3, n_rounds=20)
    assert a.predict(small_data["rows"][:50]) == b.predict(small_data["rows"][:50])


def test_end_to_end_recovers_true_drivers(medium_rows):
    rows, truth = medium_rows
    drivers = list(TRUE_COEFS)
    b = train(rows, "lr", "none", features=drivers, l2=0.1)
    ev = evaluate(b, rows, truth=truth)
    got = {c["feature"]: c["recovered"] for c in ev["coefficients"]}
    for f in ("usage_trend", "failed_payments_60d", "plan_basic", "plan_enterprise", "tickets_60d", "days_since_last_login"):
        t = TRUE_COEFS[f]
        assert got[f] * t > 0, f
        assert abs(got[f] - t) <= 0.5 * abs(t), (f, got[f], t)
    # tenure: right sign; frailty selection makes the fitted effect stronger than the true one
    assert got["tenure_months"] < 0


def test_calibration_fixes_a_miscalibrated_model(medium_rows):
    rows, _ = medium_rows
    # heavy L2 shrinks probabilities toward the base rate: an underconfident model
    raw = train(rows, "lr", "none", l2=20000.0)
    fixed = train(rows, "lr", "platt", l2=20000.0)
    _, test = time_split(rows, raw.test_from)
    _, y = matrix(test, raw.features)
    assert brier(y, fixed.predict(test)) < brier(y, raw.predict(test))
