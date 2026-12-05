import math

import pytest

from churn_lab import metrics as M


def test_auc_textbook_example():
    assert M.roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)


def test_auc_perfect_and_reversed():
    assert M.roc_auc([0, 0, 1, 1], [1, 2, 3, 4]) == 1.0
    assert M.roc_auc([0, 0, 1, 1], [4, 3, 2, 1]) == 0.0


def test_auc_single_tie_counts_half():
    assert M.roc_auc([0, 1], [0.5, 0.5]) == 0.5


def test_auc_partial_ties_by_hand():
    # pairs (pos, neg): (.5,.2)=1 (.5,.5)=.5 (.9,.2)=1 (.9,.5)=1 -> 3.5 / 4
    assert M.roc_auc([0, 0, 1, 1], [0.2, 0.5, 0.5, 0.9]) == pytest.approx(0.875)


def test_auc_many_ties_by_hand():
    # pos [3,2,1] vs neg [3,1]: .5 + 1 + 0 + 1 + 0 + .5 = 3 of 6
    assert M.roc_auc([1, 0, 1, 0, 1], [3, 3, 2, 1, 1]) == pytest.approx(0.5)


def test_auc_all_tied_is_half():
    assert M.roc_auc([0, 1, 0, 1, 1], [7] * 5) == 0.5


def test_auc_invariant_to_monotone_transform():
    y = [0, 1, 0, 1, 1, 0, 0, 1]
    s = [0.1, 0.7, 0.3, 0.3, 0.9, 0.2, 0.6, 0.65]
    assert M.roc_auc(y, s) == pytest.approx(M.roc_auc(y, [math.exp(3 * v) for v in s]))


def test_auc_needs_both_classes():
    with pytest.raises(ValueError):
        M.roc_auc([1, 1], [0.2, 0.3])
    with pytest.raises(ValueError):
        M.roc_auc([0, 1], [0.2])


def test_average_ranks_ties():
    assert M.average_ranks([10, 20, 20, 30]) == [1, 2.5, 2.5, 4]
    assert M.average_ranks([5, 5, 5]) == [2, 2, 2]


def test_roc_curve_points():
    pts = M.roc_curve([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert [(f, t) for f, t, _ in pts] == [(0, 0), (0, 0.5), (0.5, 0.5), (0.5, 1), (1, 1)]


def test_roc_curve_groups_ties_into_one_step():
    pts = M.roc_curve([0, 1], [0.5, 0.5])
    assert [(f, t) for f, t, _ in pts] == [(0, 0), (1, 1)]


def test_pr_auc_by_hand():
    # thresholds .9 (R .5, P 1), .8 (R .5), .7 (R 1, P 2/3) -> .5 + .5 * 2/3
    assert M.pr_auc([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx(5 / 6)
    assert M.pr_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(5 / 6)


def test_pr_auc_tie_and_perfect():
    assert M.pr_auc([1, 0], [0.5, 0.5]) == pytest.approx(0.5)
    assert M.pr_auc([0, 1, 1], [0.1, 0.8, 0.9]) == 1.0


def test_pr_curve_last_point_full_recall():
    rec, prec, _ = M.pr_curve([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1])[-1]
    assert rec == 1.0 and prec == 0.5


def test_log_loss_by_hand():
    expected = -(math.log(0.8) + math.log(0.7)) / 2
    assert M.log_loss([1, 0], [0.8, 0.3]) == pytest.approx(expected)
    assert M.log_loss([1, 0], [0.8, 0.3]) == pytest.approx(0.2899092, abs=1e-6)


def test_log_loss_clips_certain_mistakes():
    v = M.log_loss([1], [0.0])
    assert math.isfinite(v) and v == pytest.approx(-math.log(1e-15))


def test_brier_by_hand():
    assert M.brier([1, 0], [0.8, 0.3]) == pytest.approx((0.04 + 0.09) / 2)
    assert M.brier([1, 0, 1], [1, 0, 1]) == 0.0
    with pytest.raises(ValueError):
        M.brier([], [])


def test_calibration_table_uniform():
    table = M.calibration_table([0, 1, 1, 0], [0.05, 0.15, 0.95, 0.92])
    assert [r["bin"] for r in table] == [0, 1, 9]
    last = table[-1]
    assert last["n"] == 2 and last["mean_pred"] == pytest.approx(0.935) and last["observed"] == 0.5


def test_calibration_table_puts_one_in_last_bin():
    table = M.calibration_table([1], [1.0])
    assert table[0]["bin"] == 9


def test_calibration_table_quantile():
    table = M.calibration_table([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4], n_bins=2, strategy="quantile")
    assert [(r["lo"], r["hi"], r["observed"]) for r in table] == [(0.1, 0.2, 0.0), (0.3, 0.4, 1.0)]
    with pytest.raises(ValueError):
        M.calibration_table([0], [0.1], strategy="bogus")


def test_ece_by_hand():
    # bins: |.05-0|*1 + |.15-1|*1 + |.935-.5|*2, over 4 rows
    assert M.expected_calibration_error([0, 1, 1, 0], [0.05, 0.15, 0.95, 0.92]) == pytest.approx(0.4425)


def test_deciles_lift_and_gains():
    y = [1, 1, 0, 0, 0, 0, 0, 0, 0, 1]
    s = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
    dec = M.deciles(y, s, groups=5)
    assert dec[0]["positives"] == 2 and dec[0]["lift"] == pytest.approx(1 / 0.3)
    assert dec[0]["cum_gain"] == pytest.approx(2 / 3)
    assert dec[-1]["cum_gain"] == 1.0 and dec[-1]["cum_share"] == 1.0
    assert sum(d["n"] for d in dec) == 10


def test_deciles_uneven_sizes_cover_all_rows():
    dec = M.deciles([1, 0] * 11 + [1], list(range(23)))
    assert sum(d["n"] for d in dec) == 23
    with pytest.raises(ValueError):
        M.deciles([1, 0], [0.1, 0.2])


def test_profit_and_break_even():
    r = M.profit_at([1, 0, 1], [0.9, 0.5, 0.1], 0.5, offer_cost=10, saved_value=200, save_rate=0.3)
    assert r == {"threshold": 0.5, "targeted": 2, "churners_reached": 1, "profit": pytest.approx(40.0)}
    assert M.break_even_threshold(10, 200, 0.3) == pytest.approx(1 / 6)


def test_cost_curve_endpoints():
    curve = M.cost_curve([1, 0], [0.9, 0.2], 10, 200, 0.3)
    assert len(curve) == 101
    assert curve[0]["targeted"] == 2 and curve[-1]["targeted"] == 0
