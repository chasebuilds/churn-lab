"""Seeded synthetic customers, event log and churn labels with a known cause.

Ground truth (documented in README and written to ``truth.json``):

    logit P(churn in the next 30 days | snapshot) = INTERCEPT + sum(TRUE_COEFS[f] * x_f) + u_i

where ``x_f`` are the point-in-time features from :mod:`churn_lab.features`
(computed from the same simulated events the builder later reads from CSV) and
``u_i ~ Normal(0, FRAILTY_SD)`` is an unobserved per-customer frailty, the noise.

Three columns in ``customers.csv`` are leakage traps. They are filled in at
export time, after the outcome is known:

* ``cancellation_reason``: only churners have one (target-derived).
* ``last_activity_date``: last login or cancellation, often after the snapshot (future-dated).
* ``winback_emails_sent``: emails sent after a customer leaves (post-outcome).

The event log also holds post-outcome event types (``cancellation``,
``winback_email``) that only ever occur on or after the churn date.
"""

from __future__ import annotations

import math
import random
from datetime import date

from .features import DEFAULT_HORIZON, MIN_TENURE_DAYS, Event, customer_features, snapshot_schedule
from .util import add_days, sigmoid

INTERCEPT = -2.8
TRUE_COEFS = {
    "usage_trend": -1.4,
    "logins_30d": -0.03,
    "days_since_last_login": 0.025,
    "tickets_60d": 0.30,
    "failed_payments_60d": 0.80,
    "plan_basic": 0.50,
    "plan_enterprise": -0.60,
    "tenure_months": -0.035,
}
FRAILTY_SD = 0.25
TRAP_COLUMNS = ["cancellation_reason", "last_activity_date", "winback_emails_sent"]
POST_OUTCOME_EVENTS = ["cancellation", "winback_email"]
PLANS = [("basic", 0.5), ("pro", 0.35), ("enterprise", 0.15)]
PRICES = {"basic": 20.0, "pro": 50.0, "enterprise": 200.0}
REGIONS = ["north", "south", "east", "west"]
REASONS = ["price", "missing_feature", "switched_competitor", "support_experience", "payment_issue", "no_longer_needed"]
DEFAULT_START = date(2024, 1, 1)
PERIOD_DAYS = 30
LOG_LEAD_DAYS = 60


def poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def _pick(rng: random.Random, weighted: list[tuple[str, float]]) -> str:
    r, acc = rng.random(), 0.0
    for name, w in weighted:
        acc += w
        if r < acc:
            return name
    return weighted[-1][0]


def true_logit(feats: dict[str, float]) -> float:
    return INTERCEPT + sum(c * feats[f] for f, c in TRUE_COEFS.items())


def _simulate_customer(i: int, seed: int, start: date, periods: int, horizon: int):
    rng = random.Random(seed * 1_000_003 + i)
    log_start = add_days(start, -LOG_LEAD_DAYS).toordinal()
    export = add_days(start, PERIOD_DAYS * periods).toordinal()
    signup = rng.randint(start.toordinal() - 365, start.toordinal() + PERIOD_DAYS * (periods - 3))
    plan = _pick(rng, PLANS)
    region = rng.choice(REGIONS)
    plan_mult = {"basic": 0.8, "pro": 1.0, "enterprise": 1.3}[plan]
    base_rate = math.exp(rng.gauss(-0.6, 0.5)) * plan_mult
    decline_start = rng.randint(log_start, export) if rng.random() < 0.35 else None
    decline_tau = rng.uniform(20, 60)
    ticket_rate = 0.012 * (3.0 if rng.random() < 0.2 else 1.0)
    fail_prob = 0.30 if rng.random() < 0.15 else 0.04
    frailty = rng.gauss(0.0, FRAILTY_SD)

    snapshot_days = {d.toordinal() for d in snapshot_schedule(start, PERIOD_DAYS, periods)}
    signup_date = date.fromordinal(signup)
    events: list[Event] = []
    churn_day: int | None = None
    first = max(signup, log_start)
    next_bill = signup + PERIOD_DAYS * math.ceil((first - signup) / PERIOD_DAYS)
    retry_day = None
    for d in range(first, export):
        if churn_day is None and d in snapshot_days and d - signup >= MIN_TENURE_DAYS:
            feats = customer_features(events, date.fromordinal(d), signup_date, plan)
            if rng.random() < sigmoid(true_logit(feats) + frailty):
                churn_day = d + rng.randrange(horizon)
        if churn_day is not None and d >= churn_day:
            break
        declining = decline_start is not None and d >= decline_start
        rate = base_rate * (max(0.05, math.exp(-(d - decline_start) / decline_tau)) if declining else 1.0)
        sessions = poisson(rng, rate)
        if sessions:
            events.append(Event(d, "login", float(sessions)))
        if rng.random() < ticket_rate * (2.0 if declining else 1.0):
            events.append(Event(d, "support_ticket", 1.0))
        if d == next_bill:
            next_bill += PERIOD_DAYS
            if rng.random() < fail_prob:
                events.append(Event(d, "payment_failed", PRICES[plan]))
                retry_day = d + 3
            else:
                events.append(Event(d, "payment_ok", PRICES[plan]))
        elif d == retry_day:
            retry_day = None
            kind = "payment_failed" if rng.random() < 0.3 else "payment_ok"
            events.append(Event(d, kind, PRICES[plan]))

    winbacks = 0
    if churn_day is not None and churn_day < export:
        events.append(Event(churn_day, "cancellation", 1.0))
        for gap in (7, 21, 45):
            if churn_day + gap < export:
                events.append(Event(churn_day + gap, "winback_email", 1.0))
                winbacks += 1
    elif churn_day is not None:
        churn_day = None  # churn falls after the export, so nobody has seen it yet
    activity = [e.day for e in events if e.kind in ("login", "cancellation")]
    customer = {
        "customer_id": f"C{i:05d}",
        "signup_date": signup_date.isoformat(),
        "plan": plan,
        "region": region,
        "churn_date": date.fromordinal(churn_day).isoformat() if churn_day is not None else "",
        "cancellation_reason": rng.choice(REASONS) if churn_day is not None else "",
        "last_activity_date": date.fromordinal(max(activity)).isoformat() if activity else "",
        "winback_emails_sent": winbacks,
    }
    return customer, events


def generate(n_customers: int = 2000, periods: int = 12, seed: int = 7, start: date = DEFAULT_START, horizon: int = DEFAULT_HORIZON):
    """Return ``(customers, events, truth)``. Same arguments give identical output."""
    if periods < 4:
        raise ValueError("periods must be at least 4")
    customers, events = [], []
    for i in range(n_customers):
        cust, evs = _simulate_customer(i, seed, start, periods, horizon)
        customers.append(cust)
        events.extend({"customer_id": cust["customer_id"], "date": date.fromordinal(e.day).isoformat(), "event_type": e.kind, "value": e.value} for e in evs)
    events.sort(key=lambda r: (r["date"], r["customer_id"], r["event_type"]))
    snapshots = snapshot_schedule(start, PERIOD_DAYS, periods)
    truth = {
        "seed": seed,
        "n_customers": n_customers,
        "start": start.isoformat(),
        "every_days": PERIOD_DAYS,
        "periods": periods,
        "horizon_days": horizon,
        "export_date": add_days(start, PERIOD_DAYS * periods).isoformat(),
        "snapshots": [s.isoformat() for s in snapshots],
        "intercept": INTERCEPT,
        "coefficients": dict(TRUE_COEFS),
        "frailty_sd": FRAILTY_SD,
        "trap_columns": TRAP_COLUMNS,
        "post_outcome_event_types": POST_OUTCOME_EVENTS,
        "churned_customers": sum(1 for c in customers if c["churn_date"]),
        "events": len(events),
    }
    return customers, events, truth


CUSTOMER_FIELDS = ["customer_id", "signup_date", "plan", "region", "churn_date", *TRAP_COLUMNS]
EVENT_FIELDS = ["customer_id", "date", "event_type", "value"]
