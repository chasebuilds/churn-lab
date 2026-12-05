from __future__ import annotations

import pytest

from churn_lab.features import build_feature_table
from churn_lab.generate import CUSTOMER_FIELDS, EVENT_FIELDS, generate
from churn_lab.util import parse_date, read_csv, write_csv


@pytest.fixture(scope="session")
def small_data(tmp_path_factory):
    """A small generated dataset round-tripped through CSV, as the CLI sees it."""
    d = tmp_path_factory.mktemp("small")
    customers, events, truth = generate(400, 8, seed=3)
    write_csv(d / "customers.csv", customers, CUSTOMER_FIELDS)
    write_csv(d / "events.csv", events, EVENT_FIELDS)
    cust, evs = read_csv(d / "customers.csv"), read_csv(d / "events.csv")
    snaps = [parse_date(s) for s in truth["snapshots"]]
    rows = build_feature_table(cust, evs, snaps)
    return {"dir": d, "customers": cust, "events": evs, "truth": truth, "snapshots": snaps, "rows": rows}


@pytest.fixture(scope="session")
def medium_rows():
    """Enough rows for coefficient recovery checks on generator data."""
    customers, events, truth = generate(1500, 12, seed=11)
    cust = [{k: str(v) for k, v in c.items()} for c in customers]
    evs = [{k: str(v) for k, v in e.items()} for e in events]
    rows = build_feature_table(cust, evs, [parse_date(s) for s in truth["snapshots"]])
    return rows, truth
