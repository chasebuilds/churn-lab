"""Point-in-time feature builder.

A snapshot is taken at 00:00 on the snapshot date, so only events dated strictly
before it are visible. The label asks: does an active customer churn on a day in
``[snapshot, snapshot + horizon)``?
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .util import add_days, parse_date

SHORT_WINDOW = 30
LONG_WINDOW = 60
RECENCY_CAP = 90
MIN_TENURE_DAYS = 60
DEFAULT_HORIZON = 30

FEATURES = [
    "logins_30d",
    "logins_prev_30d",
    "usage_trend",
    "days_since_last_login",
    "tickets_30d",
    "tickets_60d",
    "days_since_last_ticket",
    "failed_payments_60d",
    "tenure_months",
    "plan_basic",
    "plan_enterprise",
]

META = ["customer_id", "snapshot_date", "label"]

# Event types the feature builder reads. Anything else in the log is ignored.
LOGIN, TICKET, PAYMENT_FAILED = "login", "support_ticket", "payment_failed"


@dataclass(frozen=True)
class Event:
    day: int  # date.toordinal()
    kind: str
    value: float


def customer_features(events: list[Event], snapshot: date, signup: date, plan: str) -> dict[str, float]:
    """Features for one customer as of ``snapshot``.

    ``events`` may contain anything, including events after the snapshot; they
    are filtered here so callers cannot leak future data by accident.
    """
    s = snapshot.toordinal()
    short_start, long_start = s - SHORT_WINDOW, s - LONG_WINDOW
    logins_30 = logins_prev = 0.0
    tickets_30 = tickets_60 = failed_60 = 0.0
    last_login = last_ticket = None
    for ev in events:
        if ev.day >= s:
            continue
        if ev.kind == LOGIN:
            if ev.day >= short_start:
                logins_30 += ev.value
            elif ev.day >= long_start:
                logins_prev += ev.value
            last_login = ev.day if last_login is None else max(last_login, ev.day)
        elif ev.kind == TICKET:
            if ev.day >= long_start:
                tickets_60 += 1
                if ev.day >= short_start:
                    tickets_30 += 1
            last_ticket = ev.day if last_ticket is None else max(last_ticket, ev.day)
        elif ev.kind == PAYMENT_FAILED and ev.day >= long_start:
            failed_60 += 1
    return {
        "logins_30d": logins_30,
        "logins_prev_30d": logins_prev,
        "usage_trend": (logins_30 - logins_prev) / (logins_30 + logins_prev + 1.0),
        "days_since_last_login": float(min(RECENCY_CAP, s - last_login)) if last_login is not None else float(RECENCY_CAP),
        "tickets_30d": tickets_30,
        "tickets_60d": tickets_60,
        "days_since_last_ticket": float(min(RECENCY_CAP, s - last_ticket)) if last_ticket is not None else float(RECENCY_CAP),
        "failed_payments_60d": failed_60,
        "tenure_months": (s - signup.toordinal()) / 30.0,
        "plan_basic": 1.0 if plan == "basic" else 0.0,
        "plan_enterprise": 1.0 if plan == "enterprise" else 0.0,
    }


def is_eligible(snapshot: date, signup: date, churn: date | None, min_tenure: int = MIN_TENURE_DAYS) -> bool:
    """Active at the snapshot and old enough for both lookback windows."""
    return (snapshot - signup).days >= min_tenure and (churn is None or churn >= snapshot)


def label_for(snapshot: date, churn: date | None, horizon: int = DEFAULT_HORIZON) -> int:
    return int(churn is not None and snapshot <= churn < add_days(snapshot, horizon))


def group_events(event_rows: list[dict[str, str]]) -> dict[str, list[Event]]:
    grouped: dict[str, list[Event]] = {}
    for row in event_rows:
        ev = Event(parse_date(row["date"]).toordinal(), row["event_type"], float(row.get("value") or 1.0))
        grouped.setdefault(row["customer_id"], []).append(ev)
    for evs in grouped.values():
        evs.sort(key=lambda e: e.day)
    return grouped


def build_feature_table(
    customers: list[dict[str, str]],
    event_rows: list[dict[str, str]],
    snapshots: list[date],
    horizon: int = DEFAULT_HORIZON,
    min_tenure: int = MIN_TENURE_DAYS,
    extra_columns: list[str] | None = None,
) -> list[dict]:
    """One row per (eligible customer, snapshot).

    ``extra_columns`` copies raw customer columns into the table. That is how a
    careless join with a CRM export looks, and it is what the leakage checker is
    for. The default copies nothing.
    """
    grouped = group_events(event_rows)
    rows: list[dict] = []
    for snap in sorted(snapshots):
        for cust in customers:
            signup = parse_date(cust["signup_date"])
            churn = parse_date(cust["churn_date"]) if cust.get("churn_date") else None
            if not is_eligible(snap, signup, churn, min_tenure):
                continue
            feats = customer_features(grouped.get(cust["customer_id"], []), snap, signup, cust["plan"])
            row = {"customer_id": cust["customer_id"], "snapshot_date": snap.isoformat(), "label": label_for(snap, churn, horizon)}
            row.update(feats)
            for col in extra_columns or []:
                row[col] = cust.get(col, "")
            rows.append(row)
    return rows


def snapshot_schedule(start: date, every: int, count: int) -> list[date]:
    return [add_days(start, every * k) for k in range(count)]
