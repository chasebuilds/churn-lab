"""Leakage checks for a feature table and its event log.

Each column gets a status (``fail``, ``warn`` or ``ok``) and plain reasons:

* future-dated: a date column holds a value on or after the row's snapshot date;
* target-derived: a categorical column splits churners from non-churners almost
  perfectly, or a numeric one separates them with AUC >= ``perfect_auc``;
* suspiciously high single-feature AUC (>= ``auc_threshold``);
* a name that suggests the value is recorded at or after the outcome.

Scores are computed overall and inside each snapshot, and the worst snapshot is
reported: a column filled in at export time is most informative at the snapshot
closest to the export, and can look harmless when snapshots are pooled.
"""

from __future__ import annotations

import random
import re
from datetime import date

from .features import META, Event, customer_features, group_events
from .metrics import roc_auc
from .util import parse_date, to_float

SUSPICIOUS_NAME = re.compile(r"cancel|churn|reason|winback|win_back|refund|exit|closed|terminat|retention_offer", re.I)


def _kind(values: list[str]) -> str:
    present = [v for v in values if v not in ("", None)]
    if not present:
        return "empty"
    if all(to_float(v) is not None for v in present):
        return "numeric"
    try:
        for v in present:
            date.fromisoformat(str(v))
        return "date"
    except ValueError:
        return "categorical"


def _groups(rows: list[dict], group: str | None) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {"__all__": list(range(len(rows)))}
    if group and rows and group in rows[0]:
        for i, r in enumerate(rows):
            out.setdefault(str(r[group]), []).append(i)
    return out


def _separation(values: list[float], y: list[int]) -> float | None:
    try:
        auc = roc_auc(y, values)
    except ValueError:
        return None
    return max(auc, 1 - auc)


def _purity(cats: list[str], y: list[int]) -> float:
    """Share of rows whose category is all-churn or all-stay, scored as the
    smaller of the positive-side and negative-side coverage."""
    stats: dict[str, list[int]] = {}
    for c, yi in zip(cats, y):
        s = stats.setdefault(c, [0, 0])
        s[0] += yi
        s[1] += 1
    pos = sum(y)
    neg = len(y) - pos
    pure_pos = sum(s[0] for s in stats.values() if s[0] == s[1])
    pure_neg = sum(s[1] for s in stats.values() if s[0] == 0)
    if not pos or not neg:
        return 0.0
    return min(pure_pos / pos, pure_neg / neg)


def check_table(rows: list[dict], label: str = "label", group: str | None = "snapshot_date", snapshot_col: str = "snapshot_date",
                auc_threshold: float = 0.9, perfect_auc: float = 0.99, purity_threshold: float = 0.95, min_class: int = 5,
                skip: list[str] | None = None) -> list[dict]:
    if not rows:
        return []
    skip = set(skip or META) | {label}
    y_all = [int(float(r[label])) for r in rows]
    groups = _groups(rows, group)
    findings = []
    for col in rows[0]:
        if col in skip:
            continue
        raw = [r.get(col, "") for r in rows]
        kind = _kind([str(v) for v in raw])
        reasons: list[str] = []
        status = "ok"
        best_auc, best_group, purity, future = None, None, None, 0

        if kind == "date" and snapshot_col in rows[0]:
            future = sum(1 for r, v in zip(rows, raw) if v and parse_date(str(v)) >= parse_date(str(r[snapshot_col])))
            if future:
                status = "fail"
                reasons.append(f"future-dated: {future} of {len(rows)} rows hold a date on or after their snapshot date")

        for gname, idx in groups.items():
            y = [y_all[i] for i in idx]
            pos = sum(y)
            if pos < min_class or len(y) - pos < min_class:
                continue
            if kind == "numeric":
                vals = [to_float(str(raw[i])) for i in idx]
                vals = [v if v is not None else float("-inf") for v in vals]
                sep = _separation(vals, y)
            elif kind == "date":
                vals = [float(parse_date(str(raw[i])).toordinal()) if raw[i] else float("-inf") for i in idx]
                sep = _separation(vals, y)
            elif kind == "categorical":
                cats = [str(raw[i]) for i in idx]
                if len(set(cats)) > max(50, len(cats) // 5):
                    continue  # identifier-like
                p = _purity(cats, y)
                if purity is None or p > purity:
                    purity = p
                rates: dict[str, list[int]] = {}
                for c, yi in zip(cats, y):
                    rates.setdefault(c, [0, 0])
                    rates[c][0] += yi
                    rates[c][1] += 1
                sep = _separation([rates[c][0] / rates[c][1] for c in cats], y)
            else:
                sep = None
            if sep is not None and (best_auc is None or sep > best_auc):
                best_auc, best_group = sep, gname

        where = "all snapshots pooled" if best_group == "__all__" else f"snapshot {best_group}"
        if purity is not None and purity >= purity_threshold:
            status = "fail"
            reasons.append(f"target-derived: its categories split churners from non-churners {purity:.0%} cleanly")
        elif best_auc is not None and best_auc >= perfect_auc:
            status = "fail"
            reasons.append(f"target-derived: single-feature AUC {best_auc:.3f} at {where} is near-perfect")
        elif best_auc is not None and best_auc >= auc_threshold:
            if status == "ok":
                status = "warn"
            reasons.append(f"suspiciously high single-feature AUC {best_auc:.3f} at {where} (threshold {auc_threshold})")
        if SUSPICIOUS_NAME.search(col):
            if status == "ok":
                status = "warn"
            reasons.append("name suggests a value recorded at or after the outcome")
        findings.append({"column": col, "kind": kind, "status": status, "max_auc": best_auc, "worst_snapshot": best_group,
                         "purity": purity, "future_rows": future, "reasons": reasons})
    order = {"fail": 0, "warn": 1, "ok": 2}
    findings.sort(key=lambda f: (order[f["status"]], -(f["max_auc"] or 0)))
    return findings


def check_events(event_rows: list[dict], customers: list[dict], min_count: int = 5) -> list[dict]:
    """Event types that only ever occur on or after a customer's churn date are
    post-outcome: they exist because the customer left, so never use them."""
    churn = {c["customer_id"]: c["churn_date"] for c in customers if c.get("churn_date")}
    stats: dict[str, list[int]] = {}
    for ev in event_rows:
        s = stats.setdefault(ev["event_type"], [0, 0])
        s[0] += 1
        cd = churn.get(ev["customer_id"])
        if cd and ev["date"] >= cd:
            s[1] += 1
    out = []
    for kind, (total, after) in sorted(stats.items()):
        share = after / total
        post = total >= min_count and share == 1.0
        reasons = [f"all {total} events fall on or after the customer's churn date"] if post else []
        out.append({"event_type": kind, "count": total, "after_churn": after, "share_after_churn": share,
                    "status": "fail" if post else "ok", "reasons": reasons})
    out.sort(key=lambda f: (f["status"] != "fail", f["event_type"]))
    return out


def verify_point_in_time(table: list[dict], customers: list[dict], event_rows: list[dict], features: list[str],
                         sample: int = 300, seed: int = 0) -> dict:
    """Recompute a sample of rows from an event log cut at the snapshot and
    compare. Any mismatch means the table saw events it should not have."""
    grouped = group_events(event_rows)
    by_id = {c["customer_id"]: c for c in customers}
    rng = random.Random(seed)
    idx = list(range(len(table)))
    rng.shuffle(idx)
    mismatches = []
    checked = 0
    for i in idx[:sample]:
        row = table[i]
        snap = parse_date(str(row["snapshot_date"]))
        cust = by_id[row["customer_id"]]
        cut: list[Event] = [e for e in grouped.get(row["customer_id"], []) if e.day < snap.toordinal()]
        expect = customer_features(cut, snap, parse_date(cust["signup_date"]), cust["plan"])
        checked += 1
        for f in features:
            got = to_float(str(row[f]))
            if got is None or abs(got - expect[f]) > 1e-6 * max(1.0, abs(expect[f])):
                mismatches.append({"customer_id": row["customer_id"], "snapshot_date": str(row["snapshot_date"]), "feature": f,
                                   "table": got, "recomputed": expect[f]})
    return {"checked_rows": checked, "mismatches": len(mismatches), "examples": mismatches[:10],
            "status": "ok" if not mismatches else "fail"}


def leakage_report(table: list[dict], customers: list[dict], event_rows: list[dict], features: list[str], **kw) -> dict:
    cols = check_table(table, **kw)
    evs = check_events(event_rows, customers)
    pit = verify_point_in_time(table, customers, event_rows, [f for f in features if f in (table[0] if table else {})])
    return {
        "columns": cols,
        "events": evs,
        "point_in_time": pit,
        "flagged_columns": [c["column"] for c in cols if c["status"] != "ok"],
        "failed_columns": [c["column"] for c in cols if c["status"] == "fail"],
        "post_outcome_event_types": [e["event_type"] for e in evs if e["status"] == "fail"],
    }
