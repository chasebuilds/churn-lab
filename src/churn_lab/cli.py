"""Command line interface: generate, features, train, evaluate, score, leakage, demo."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from . import __version__
from . import metrics as M
from .features import DEFAULT_HORIZON, FEATURES, MIN_TENURE_DAYS, build_feature_table, snapshot_schedule
from .generate import CUSTOMER_FIELDS, EVENT_FIELDS, generate
from .leakage import leakage_report
from .pipeline import DEFAULT_COSTS, Bundle, compare, evaluate, time_split, train
from .report import FORMATS, render, to_text
from .util import fmt_cell, parse_date, read_csv, read_json, write_csv, write_json


def _emit(text: str, out: str | None) -> None:
    if out:
        Path(out).write_text(text, encoding="utf-8")
        print(f"wrote {out}", file=sys.stderr)
    else:
        sys.stdout.write(text)


def _snapshots(args) -> list:
    if args.snapshots:
        return [parse_date(s) for s in args.snapshots.split(",") if s.strip()]
    if args.truth:
        return [parse_date(s) for s in read_json(args.truth)["snapshots"]]
    if args.start and args.count:
        return snapshot_schedule(parse_date(args.start), args.every, args.count)
    raise SystemExit("give --snapshots, --truth, or --start with --count")


def _costs(args) -> dict:
    return {"offer_cost": args.offer_cost, "saved_value": args.saved_value, "save_rate": args.save_rate}


def _load_table(path: str) -> list[dict]:
    rows = read_csv(path)
    if not rows:
        raise SystemExit(f"{path} has no rows")
    return rows


def cmd_generate(args) -> int:
    customers, events, truth = generate(args.customers, args.periods, args.seed, parse_date(args.start), args.horizon)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "customers.csv", customers, CUSTOMER_FIELDS)
    write_csv(out / "events.csv", events, EVENT_FIELDS)
    write_json(out / "truth.json", truth)
    summary = {"customers": len(customers), "events": len(events), "churned_customers": truth["churned_customers"],
               "snapshots": len(truth["snapshots"]), "out": str(out)}
    _emit(json.dumps(summary, indent=2) + "\n" if args.format == "json" else
          "".join(f"{k}: {v}\n" for k, v in summary.items()), None)
    return 0


def cmd_features(args) -> int:
    customers = read_csv(args.customers)
    events = read_csv(args.events)
    extra = []
    if args.include:
        extra = [c for c in customers[0] if c not in ("customer_id", "signup_date", "plan", "churn_date")] if args.include == "all" else args.include.split(",")
    rows = build_feature_table(customers, events, _snapshots(args), args.horizon, args.min_tenure, extra)
    fields = ["customer_id", "snapshot_date", "label", *FEATURES, *extra]
    write_csv(args.out, rows, fields)
    pos = sum(r["label"] for r in rows)
    print(f"rows: {len(rows)}  churn rows: {pos}  rate: {pos / max(1, len(rows)):.3%}  -> {args.out}")
    return 0


def cmd_train(args) -> int:
    rows = _load_table(args.features)
    params = {"l2": args.l2}
    if args.model == "gbm":
        params.update(n_rounds=args.rounds, learning_rate=args.learning_rate, min_leaf=args.min_leaf, subsample=args.subsample)
    feats = args.use.split(",") if args.use else None
    bundle = train(rows, args.model, args.calibration, args.test_from, feats, seed=args.seed, **params)
    write_json(args.out, bundle.to_dict())
    info = {"model": bundle.model.kind, "calibration": bundle.calibrator.kind, "features": len(bundle.features),
            "fit_snapshots": len(bundle.fit_snapshots), "calibration_snapshot": bundle.calibration_snapshot,
            "test_from": bundle.test_from, "out": args.out}
    print(json.dumps(info, indent=2) if args.format == "json" else "\n".join(f"{k}: {v}" for k, v in info.items()))
    return 0


def cmd_evaluate(args) -> int:
    rows = _load_table(args.features)
    bundle = Bundle.from_dict(read_json(args.model))
    truth = read_json(args.truth) if args.truth else None
    ev = evaluate(bundle, rows, _costs(args), truth)
    report = {"title": "churn-lab evaluation", "evaluation": ev, "truth": truth}
    _emit(render(report, args.format), args.out)
    return 0


def cmd_score(args) -> int:
    rows = _load_table(args.features)
    bundle = Bundle.from_dict(read_json(args.model))
    raw = bundle.predict_raw(rows)
    cal = bundle.calibrator.transform(raw)
    thr = M.break_even_threshold(args.offer_cost, args.saved_value, args.save_rate)
    order = sorted(range(len(rows)), key=lambda i: -cal[i])
    rank = {i: k + 1 for k, i in enumerate(order)}
    out = [{"customer_id": r["customer_id"], "snapshot_date": r["snapshot_date"], "raw_score": raw[i], "churn_probability": cal[i],
            "rank": rank[i], "offer": int(cal[i] >= thr)} for i, r in enumerate(rows)]
    out.sort(key=lambda r: r["rank"])
    if args.format == "json":
        _emit(json.dumps({"threshold": thr, "scores": out}, indent=2) + "\n", args.out)
    elif args.out:
        write_csv(args.out, out)
        print(f"scored {len(out)} rows, {sum(r['offer'] for r in out)} above threshold {thr:.3f} -> {args.out}", file=sys.stderr)
    else:
        w = csv.DictWriter(sys.stdout, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: fmt_cell(v) for k, v in r.items()} for r in out)
    return 0


def _leak_table(customers, events, snapshots, horizon=DEFAULT_HORIZON):
    extra = [c for c in customers[0] if c not in ("customer_id", "signup_date", "plan", "churn_date")]
    return build_feature_table(customers, events, snapshots, horizon, MIN_TENURE_DAYS, extra)


def cmd_leakage(args) -> int:
    customers = read_csv(args.customers)
    events = read_csv(args.events)
    table = read_csv(args.features) if args.features else _leak_table(customers, events, _snapshots(args), args.horizon)
    rep = leakage_report(table, customers, events, FEATURES, auc_threshold=args.auc_threshold)
    if args.format == "json":
        text = json.dumps(rep, indent=2) + "\n"
    elif args.format in ("text", "md", "csv"):
        report = {"title": "churn-lab leakage check", "leakage": rep}
        text = render(report, args.format)
    else:
        raise SystemExit("leakage supports text, md, json, csv (the HTML report comes from evaluate or demo)")
    _emit(text, args.out)
    return 2 if args.strict and rep["failed_columns"] else 0


def run_demo(out: Path, customers: int = 2000, periods: int = 12, seed: int = 7, costs: dict | None = None) -> dict:
    """Generate, build features, train two models, evaluate, check leakage, write every format."""
    out.mkdir(parents=True, exist_ok=True)
    cust, events, truth = generate(customers, periods, seed)
    write_csv(out / "customers.csv", cust, CUSTOMER_FIELDS)
    write_csv(out / "events.csv", events, EVENT_FIELDS)
    write_json(out / "truth.json", truth)
    cust_s, events_s = read_csv(out / "customers.csv"), read_csv(out / "events.csv")
    snaps = [parse_date(s) for s in truth["snapshots"]]
    rows = build_feature_table(cust_s, events_s, snaps)
    write_csv(out / "features.csv", rows, ["customer_id", "snapshot_date", "label", *FEATURES])
    rows = read_csv(out / "features.csv")

    lr = train(rows, "lr", "platt", seed=seed)
    gbm = train(rows, "gbm", "isotonic", seed=seed, n_rounds=120, learning_rate=0.1)
    const = train(rows, "constant", "none")
    write_json(out / "model_lr.json", lr.to_dict())
    write_json(out / "model_gbm.json", gbm.to_dict())
    ev = evaluate(lr, rows, costs, truth)
    ev_gbm = evaluate(gbm, rows, costs, truth)
    leak_rows = _leak_table(cust_s, events_s, snaps)
    leak = leakage_report(leak_rows, cust_s, events_s, FEATURES)
    _, test = time_split(rows, lr.test_from)
    report = {
        "title": "Churn scoring demo",
        "dataset": {"customers": customers, "seed": seed, "periods": periods, "events": len(events), "churned_customers": truth["churned_customers"],
                    "feature_rows": len(rows), "snapshots": f"{truth['snapshots'][0]} .. {truth['snapshots'][-1]}", "test_rows": len(test)},
        "evaluation": ev,
        "comparison": compare(rows, {"constant (base rate)": const, "logistic + platt": lr, "boosted stumps + isotonic": gbm}),
        "leakage": leak,
        "truth": truth,
        "extra_roc": [("boosted stumps", ev_gbm["roc"], "s2")],
        "extra_importance": {"Boosted stumps": ev_gbm["importance"]},
        "gbm_evaluation": {k: ev_gbm[k] for k in ("raw", "calibrated", "top_decile_lift", "threshold")},
    }
    for fmt, name in (("html", "report.html"), ("md", "report.md"), ("json", "report.json"), ("csv", "report.csv"), ("text", "report.txt")):
        (out / name).write_text(render(report, fmt), encoding="utf-8")
    return report


def cmd_demo(args) -> int:
    report = run_demo(Path(args.out), args.customers, args.periods, args.seed, _costs(args))
    ev = report["evaluation"]
    th = ev["threshold"]
    lines = [
        f"churn-lab demo -> {args.out}",
        f"test rows {ev['n_test']}, churners {ev['test_positives']}, base rate {ev['base_rate']:.3f}",
        f"ROC AUC {ev['calibrated']['roc_auc']:.3f}  PR AUC {ev['calibrated']['pr_auc']:.3f}",
        f"Brier raw {ev['raw']['brier']:.4f} -> calibrated {ev['calibrated']['brier']:.4f}",
        f"top-decile lift {ev['top_decile_lift']:.2f}",
        f"threshold {th['chosen']:.3f}: {th['chosen_result']['targeted']} offers, profit {th['chosen_result']['profit']:,.0f}",
        f"leakage: failed {report['leakage']['failed_columns']}, post-outcome events {report['leakage']['post_outcome_event_types']}",
        "open report.html in a browser for charts",
    ]
    if args.format == "text":
        print("\n".join(lines))
    else:
        sys.stdout.write(render(report, args.format) if args.format != "html" else to_text(report))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="churn-lab", description="Churn scoring from event data with from-scratch models (synthetic data).")
    p.add_argument("--version", action="version", version=f"churn-lab {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_snapshot_args(sp):
        sp.add_argument("--truth", help="truth.json from generate (supplies snapshot dates)")
        sp.add_argument("--snapshots", help="comma-separated ISO dates")
        sp.add_argument("--start", help="first snapshot date (with --every and --count)")
        sp.add_argument("--every", type=int, default=30)
        sp.add_argument("--count", type=int)
        sp.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, help="label window in days")

    def add_cost_args(sp):
        sp.add_argument("--offer-cost", type=float, default=DEFAULT_COSTS["offer_cost"])
        sp.add_argument("--saved-value", type=float, default=DEFAULT_COSTS["saved_value"])
        sp.add_argument("--save-rate", type=float, default=DEFAULT_COSTS["save_rate"])

    g = sub.add_parser("generate", help="write synthetic customers.csv, events.csv, truth.json")
    g.add_argument("--customers", type=int, default=2000)
    g.add_argument("--periods", type=int, default=12)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--start", default="2024-01-01")
    g.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    g.add_argument("--out", default="data")
    g.add_argument("--format", choices=("text", "json"), default="text")
    g.set_defaults(func=cmd_generate)

    f = sub.add_parser("features", help="build point-in-time features from an event log")
    f.add_argument("--events", required=True)
    f.add_argument("--customers", required=True)
    add_snapshot_args(f)
    f.add_argument("--min-tenure", type=int, default=MIN_TENURE_DAYS)
    f.add_argument("--include", help="customer columns to copy in, or 'all' (unsafe; for leakage demos)")
    f.add_argument("--out", default="features.csv")
    f.set_defaults(func=cmd_features)

    t = sub.add_parser("train", help="fit a model on early snapshots, calibrate on the next")
    t.add_argument("--features", required=True)
    t.add_argument("--model", choices=("lr", "gbm", "constant"), default="lr")
    t.add_argument("--calibration", choices=("platt", "isotonic", "none"), default="platt")
    t.add_argument("--test-from", help="first test snapshot (default: third-last snapshot)")
    t.add_argument("--use", help="comma-separated feature columns (default: builder features)")
    t.add_argument("--l2", type=float, default=1.0)
    t.add_argument("--rounds", type=int, default=150)
    t.add_argument("--learning-rate", type=float, default=0.1)
    t.add_argument("--min-leaf", type=int, default=20)
    t.add_argument("--subsample", type=float, default=0.8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default="model.json")
    t.add_argument("--format", choices=("text", "json"), default="text")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="score the test snapshots and report")
    e.add_argument("--features", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--truth", help="truth.json to compare coefficients")
    add_cost_args(e)
    e.add_argument("--format", choices=FORMATS, default="text")
    e.add_argument("--out")
    e.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("score", help="score rows with a saved model")
    s.add_argument("--features", required=True)
    s.add_argument("--model", required=True)
    add_cost_args(s)
    s.add_argument("--format", choices=("csv", "json"), default="csv")
    s.add_argument("--out")
    s.set_defaults(func=cmd_score)

    lk = sub.add_parser("leakage", help="check a feature table and event log for leakage")
    lk.add_argument("--events", required=True)
    lk.add_argument("--customers", required=True)
    lk.add_argument("--features", help="feature table to check (default: build one joined with every customer column)")
    add_snapshot_args(lk)
    lk.add_argument("--auc-threshold", type=float, default=0.9)
    lk.add_argument("--strict", action="store_true", help="exit 2 when any column fails")
    lk.add_argument("--format", choices=("text", "md", "json", "csv"), default="text")
    lk.add_argument("--out")
    lk.set_defaults(func=cmd_leakage)

    d = sub.add_parser("demo", help="run the whole pipeline and write reports")
    d.add_argument("--out", default="demo-out")
    d.add_argument("--customers", type=int, default=2000)
    d.add_argument("--periods", type=int, default=12)
    d.add_argument("--seed", type=int, default=7)
    add_cost_args(d)
    d.add_argument("--format", choices=FORMATS, default="text")
    d.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "cmd", None) == "leakage" and not (args.features or args.truth or args.snapshots or (args.start and args.count)):
        raise SystemExit("leakage needs --features, or snapshot dates via --truth, --snapshots or --start/--count")
    return args.func(args)

