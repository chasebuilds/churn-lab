import random

import pytest

from churn_lab.calibration import IdentityCalibrator, IsotonicCalibrator, PlattScaler, calibrator_from_dict, make_calibrator
from churn_lab.metrics import brier, roc_auc
from churn_lab.util import logit, sigmoid


def _miscalibrated(n, seed, stretch=3.0, shift=1.0):
    """True probabilities, plus scores that are overconfident and biased."""
    rng = random.Random(seed)
    y, p_bad = [], []
    for _ in range(n):
        z = rng.gauss(-1.5, 1.0)
        y.append(int(rng.random() < sigmoid(z)))
        p_bad.append(sigmoid(stretch * z + shift))
    return y, p_bad


def test_platt_improves_brier_on_held_out_rows():
    y, p = _miscalibrated(6000, 1)
    cal = PlattScaler().fit(p[:3000], y[:3000])
    after = cal.transform(p[3000:])
    assert brier(y[3000:], after) < brier(y[3000:], p[3000:]) - 0.01
    # it undoes the stretch: a is about 1/3
    assert cal.a == pytest.approx(1 / 3, abs=0.06)


def test_isotonic_improves_brier_on_held_out_rows():
    y, p = _miscalibrated(6000, 2)
    cal = IsotonicCalibrator().fit(p[:3000], y[:3000])
    assert brier(y[3000:], cal.transform(p[3000:])) < brier(y[3000:], p[3000:]) - 0.01


def test_calibration_keeps_ranking():
    y, p = _miscalibrated(2000, 3)
    cal = PlattScaler().fit(p, y)
    assert roc_auc(y, cal.transform(p)) == pytest.approx(roc_auc(y, p))


def test_pav_by_hand():
    # y by score order: 1, 0, 0, 1 -> pools first three to 1/3, last stays 1
    cal = IsotonicCalibrator(eps=0.0).fit([0.1, 0.2, 0.3, 0.4], [1, 0, 0, 1])
    assert cal.y == pytest.approx([1 / 3, 1.0])
    assert cal.x == pytest.approx([0.2, 0.4])


def test_isotonic_output_is_monotone_and_clipped():
    y, p = _miscalibrated(1500, 4)
    cal = IsotonicCalibrator().fit(p, y)
    grid = [i / 100 for i in range(101)]
    out = cal.transform(grid)
    assert all(a <= b + 1e-12 for a, b in zip(out, out[1:]))
    assert min(out) >= 1e-4 and max(out) <= 1 - 1e-4


def test_isotonic_ties_get_one_value():
    cal = IsotonicCalibrator(eps=0.0).fit([0.5, 0.5, 0.5, 0.9], [1, 0, 0, 1])
    assert cal.transform([0.5])[0] == pytest.approx(1 / 3)


def test_platt_identity_on_calibrated_scores():
    rng = random.Random(5)
    p = [sigmoid(rng.gauss(0, 1.5)) for _ in range(5000)]
    y = [int(rng.random() < v) for v in p]
    cal = PlattScaler().fit(p, y)
    assert cal.a == pytest.approx(1.0, abs=0.12) and cal.b == pytest.approx(0.0, abs=0.12)


def test_round_trip_and_factory():
    y, p = _miscalibrated(500, 6)
    for kind in ("platt", "isotonic", "none"):
        cal = make_calibrator(kind).fit(p, y)
        back = calibrator_from_dict(cal.to_dict())
        assert back.transform(p[:10]) == pytest.approx(cal.transform(p[:10]))
    assert isinstance(make_calibrator("none"), IdentityCalibrator)
    with pytest.raises(ValueError):
        make_calibrator("magic")


def test_logit_is_clipped():
    assert logit(0.0) < -20 and logit(1.0) > 20
