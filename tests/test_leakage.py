import random

import pytest

from churn_lab.features import FEATURES, build_feature_table
from churn_lab.generate import TRAP_COLUMNS
from churn_lab.leakage import check_events, check_table, leakage_report


def _by_col(findings):
    return {f["column"]: f for f in findings}


def _rows(n=40, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        y = int(i % 2 == 0)
        rows.append({"customer_id": f"c{i}", "snapshot_date": "2024-03-01", "label": y,
                     "noise": rng.random(), "region": rng.choice("nsew")})
    return rows


@pytest.fixture(scope="module")
def leak_table(small_data):
    extra = ["region", *TRAP_COLUMNS]
    return build_feature_table(small_data["customers"], small_data["events"], small_data["snapshots"], extra_columns=extra)


@pytest.fixture(scope="module")
def small_report(small_data, leak_table):
    return leakage_report(leak_table, small_data["customers"], small_data["events"], FEATURES)


def test_all_three_traps_fail(small_report):
    assert set(small_report["failed_columns"]) == set(TRAP_COLUMNS)


def test_clean_features_are_not_flagged(small_report):
    found = _by_col(small_report["columns"])
    for f in [*FEATURES, "region"]:
        assert found[f]["status"] == "ok", (f, found[f])


def test_trap_reasons_are_specific(small_report):
    found = _by_col(small_report["columns"])
    assert any("future-dated" in r for r in found["last_activity_date"]["reasons"])
    assert any("target-derived" in r for r in found["cancellation_reason"]["reasons"])
    assert found["winback_emails_sent"]["max_auc"] >= 0.99


def test_post_outcome_event_types_found(small_report):
    assert set(small_report["post_outcome_event_types"]) == {"cancellation", "winback_email"}


def test_point_in_time_section_passes(small_report):
    assert small_report["point_in_time"]["status"] == "ok"


def test_future_dated_column_by_hand():
    rows = _rows()
    for i, r in enumerate(rows):
        r["seen"] = "2024-03-05" if i == 3 else "2024-02-01"
        r["safe_date"] = "2024-02-28"
    found = _by_col(check_table(rows))
    assert found["seen"]["status"] == "fail" and found["seen"]["future_rows"] == 1
    assert found["safe_date"]["status"] == "ok"


def test_snapshot_date_itself_counts_as_future():
    rows = _rows()
    for r in rows:
        r["d"] = r["snapshot_date"]
    assert _by_col(check_table(rows))["d"]["future_rows"] == len(rows)


def test_target_derived_categorical_by_hand():
    rows = _rows()
    for r in rows:
        r["why_left"] = random.Random(r["customer_id"]).choice(["price", "bugs"]) if r["label"] else ""
    found = _by_col(check_table(rows))
    assert found["why_left"]["status"] == "fail" and found["why_left"]["purity"] == 1.0


def test_clean_categorical_and_noise_pass():
    found = _by_col(check_table(_rows(200, 3)))
    assert found["region"]["status"] == "ok"
    assert found["noise"]["status"] == "ok"


def test_high_auc_numeric_warns():
    rows = _rows(200, 4)
    rng = random.Random(1)
    for r in rows:
        r["strong"] = r["label"] * 2.6 + rng.gauss(0, 1)
    f = _by_col(check_table(rows))["strong"]
    assert f["status"] == "warn" and 0.9 <= f["max_auc"] < 0.99
    assert any("suspiciously high" in r for r in f["reasons"])


def test_perfect_numeric_fails():
    rows = _rows()
    for r in rows:
        r["copy"] = r["label"] * 10
    assert _by_col(check_table(rows))["copy"]["status"] == "fail"


def test_suspicious_name_warns_even_when_harmless():
    rows = _rows()
    for r in rows:
        r["churn_score_v2"] = r["noise"]
    f = _by_col(check_table(rows))["churn_score_v2"]
    assert f["status"] == "warn" and any("name" in r for r in f["reasons"])


def test_threshold_is_configurable():
    rows = _rows(200, 4)
    rng = random.Random(1)
    for r in rows:
        r["strong"] = r["label"] * 2.6 + rng.gauss(0, 1)
    assert _by_col(check_table(rows, auc_threshold=0.98))["strong"]["status"] == "ok"


def test_too_few_of_a_class_skips_auc():
    rows = _rows(8)
    assert _by_col(check_table(rows))["noise"]["max_auc"] is None


def test_check_events_by_hand():
    customers = [{"customer_id": "a", "churn_date": "2024-02-01"}, {"customer_id": "b", "churn_date": ""}]
    events = [{"customer_id": "a", "date": f"2024-02-0{i}", "event_type": "goodbye_survey"} for i in range(1, 7)]
    events += [{"customer_id": "b", "date": "2024-03-01", "event_type": "login"}, {"customer_id": "a", "date": "2024-01-01", "event_type": "login"}]
    found = {e["event_type"]: e for e in check_events(events, customers)}
    assert found["goodbye_survey"]["status"] == "fail" and found["login"]["status"] == "ok"
    assert found["login"]["after_churn"] == 0


def test_empty_table():
    assert check_table([]) == []
