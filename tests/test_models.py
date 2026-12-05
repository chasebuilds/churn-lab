import json
import random

import pytest

from churn_lab.metrics import log_loss, roc_auc
from churn_lab.models import ConstantModel, GradientBoostedStumps, LogisticRegression, model_from_dict, solve
from churn_lab.util import sigmoid

TRUE_B0, TRUE_W = -0.7, [1.0, -0.8, 0.5, 1.2]


def _logistic_data(n, seed):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        row = [rng.gauss(0, 1), rng.gauss(2, 3), rng.uniform(0, 4), float(rng.random() < 0.3)]
        p = sigmoid(TRUE_B0 + sum(w * v for w, v in zip(TRUE_W, row)))
        X.append(row)
        y.append(int(rng.random() < p))
    return X, y


@pytest.fixture(scope="module")
def logistic_data():
    return _logistic_data(8000, 1)


def test_solve_small_system():
    x = solve([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0])
    assert x == pytest.approx([0.8, 1.4])


def test_solve_needs_pivoting_and_rejects_singular():
    assert solve([[0.0, 1.0], [1.0, 0.0]], [2.0, 3.0]) == pytest.approx([3.0, 2.0])
    with pytest.raises(ValueError):
        solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])


def test_logistic_recovers_known_coefficients(logistic_data):
    X, y = logistic_data
    m = LogisticRegression(l2=0.01).fit(X, y, ["a", "b", "c", "d"])
    for f, w in zip("abcd", TRUE_W):
        assert m.coefficients[f] == pytest.approx(w, abs=0.12), f
    assert m.intercept == pytest.approx(TRUE_B0, abs=0.2)
    assert m.n_iter < 20


def test_logistic_raw_and_standardized_paths_agree(logistic_data):
    X, y = logistic_data
    m = LogisticRegression(l2=1.0).fit(X[:500], y[:500])
    row = X[0]
    z = m.intercept + sum(m.coefficients[f] * v for f, v in zip(m.features, row))
    assert m.decision(row) == pytest.approx(z)


def test_l2_shrinks_weights(logistic_data):
    X, y = logistic_data
    loose = LogisticRegression(l2=0.01).fit(X[:1000], y[:1000])
    tight = LogisticRegression(l2=500.0).fit(X[:1000], y[:1000])
    assert sum(abs(v) for v in tight.standardized.values()) < 0.5 * sum(abs(v) for v in loose.standardized.values())


def test_logistic_is_deterministic(logistic_data):
    X, y = logistic_data
    a = LogisticRegression().fit(X[:800], y[:800]).w
    b = LogisticRegression().fit(X[:800], y[:800]).w
    assert a == b


def test_logistic_handles_constant_column():
    X = [[1.0, float(i % 2)] for i in range(40)]
    y = [i % 2 for i in range(40)]
    m = LogisticRegression(l2=1.0).fit(X, y)
    assert m.coefficients["x0"] == 0.0 and m.coefficients["x1"] > 0


def test_logistic_round_trip(logistic_data):
    X, y = logistic_data
    m = LogisticRegression().fit(X[:300], y[:300], list("abcd"))
    back = model_from_dict(json.loads(json.dumps(m.to_dict())))
    assert back.predict_proba(X[:20]) == pytest.approx(m.predict_proba(X[:20]))


def test_importance_sums_to_one(logistic_data):
    X, y = logistic_data
    m = LogisticRegression().fit(X[:500], y[:500])
    assert sum(m.importance().values()) == pytest.approx(1.0)


def test_boosting_beats_constant_baseline(logistic_data):
    X, y = logistic_data
    train_X, train_y, test_X, test_y = X[:3000], y[:3000], X[3000:5000], y[3000:5000]
    gbm = GradientBoostedStumps(n_rounds=60, learning_rate=0.2).fit(train_X, train_y)
    const = ConstantModel().fit(train_X, train_y)
    assert log_loss(test_y, gbm.predict_proba(test_X)) < log_loss(test_y, const.predict_proba(test_X)) - 0.05
    assert roc_auc(test_y, gbm.predict_proba(test_X)) > 0.75


def test_boosting_is_deterministic_for_a_seed(logistic_data):
    X, y = logistic_data
    a = GradientBoostedStumps(n_rounds=15, seed=4).fit(X[:600], y[:600])
    b = GradientBoostedStumps(n_rounds=15, seed=4).fit(X[:600], y[:600])
    c = GradientBoostedStumps(n_rounds=15, seed=5).fit(X[:600], y[:600])
    assert a.stumps == b.stumps
    assert a.stumps != c.stumps


def test_single_stump_finds_the_step():
    X = [[float(i)] for i in range(100)]
    y = [int(i >= 60) for i in range(100)]
    m = GradientBoostedStumps(n_rounds=1, learning_rate=1.0, min_leaf=5, subsample=1.0).fit(X, y)
    j, thr, left, right = m.stumps[0]
    assert j == 0 and 59 <= thr < 60
    assert left < 0 < right


def test_boosting_split_rule_matches_prediction_rule():
    # values equal to a threshold must land on the same side in fit and predict
    X = [[float(i % 5)] for i in range(200)]
    y = [int(i % 5 >= 3) for i in range(200)]
    m = GradientBoostedStumps(n_rounds=30, learning_rate=0.5, min_leaf=5, subsample=1.0).fit(X, y)
    p = m.predict_proba([[0.0], [2.0], [3.0], [4.0]])
    assert p[0] < 0.1 and p[1] < 0.1 and p[2] > 0.9 and p[3] > 0.9


def test_boosting_round_trip_and_importance(logistic_data):
    X, y = logistic_data
    m = GradientBoostedStumps(n_rounds=10).fit(X[:400], y[:400], list("abcd"))
    back = model_from_dict(json.loads(json.dumps(m.to_dict())))
    assert back.predict_proba(X[:30]) == pytest.approx(m.predict_proba(X[:30]))
    assert sum(m.importance().values()) == pytest.approx(1.0)


def test_constant_model():
    m = ConstantModel().fit([[0]] * 4, [1, 0, 0, 0])
    assert m.predict_proba([[1], [2]]) == [pytest.approx(1.5 / 5)] * 2
    assert model_from_dict(m.to_dict()).rate == m.rate
