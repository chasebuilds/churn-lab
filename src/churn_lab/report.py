"""Render evaluation and leakage results as text, Markdown, JSON, CSV or a self-contained HTML page."""

from __future__ import annotations

import csv
import io
import json
import math
from html import escape

from . import __version__
from .svg import bar_chart, line_chart, profit_chart

FORMATS = ("text", "md", "json", "csv", "html")


def _f(v, digits=4) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _pct(v) -> str:
    return "n/a" if v is None else f"{v:.1%}"


def _money(v) -> str:
    return f"{v:,.0f}"


# ---------------------------------------------------------------- text and markdown

def _md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _text_table(headers: list[str], rows: list[list]) -> str:
    cells = [headers] + [[str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in cells]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def _sections(report: dict) -> list[tuple[str, list[str], list[list]] | tuple[str, str]]:
    """Shared content for text and Markdown: (title, headers, rows) or (title, paragraph)."""
    out: list = []
    ds = report.get("dataset")
    if ds:
        out.append(("Dataset", ["item", "value"], [[k, v] for k, v in ds.items()]))
    ev = report.get("evaluation")
    if ev:
        out.append((f"Evaluation ({ev['model']}, {ev['calibration']} calibration)", ["metric", "raw", "calibrated"],
                    [[m, _f(ev["raw"][m]), _f(ev["calibrated"][m])] for m in ("roc_auc", "pr_auc", "log_loss", "brier", "ece")]))
        out.append(("Split", ["item", "value"], [
            ["fit snapshots", f"{ev['fit_snapshots'][0]} .. {ev['fit_snapshots'][-1]}" if ev["fit_snapshots"] else "n/a"],
            ["calibration snapshot", ev["calibration_snapshot"] or "none"],
            ["test from", ev["test_from"]], ["test rows", ev["n_test"]], ["test churners", ev["test_positives"]],
            ["base rate", _pct(ev["base_rate"])], ["constant-model Brier", _f(ev["baseline"]["brier"])],
            ["constant-model log loss", _f(ev["baseline"]["log_loss"])]]))
        out.append(("Calibration (test, calibrated, equal-count bins)", ["predicted range", "n", "mean predicted", "observed"],
                    [[f"{r['lo']:.3f}-{r['hi']:.3f}", r["n"], _pct(r["mean_pred"]), _pct(r["observed"])] for r in ev["calibration_cal"]]))
        out.append(("Lift and cumulative gains by decile", ["decile", "n", "churners", "rate", "lift", "cum gain"],
                    [[d["decile"], d["n"], d["positives"], _pct(d["rate"]), f"{d['lift']:.2f}", _pct(d["cum_gain"])] for d in ev["deciles"]]))
        th, c = ev["threshold"], ev["costs"]
        out.append(("Threshold (cost-based)", ["item", "value"], [
            ["offer cost", c["offer_cost"]], ["saved customer value", c["saved_value"]], ["save rate", c["save_rate"]],
            ["chosen threshold", f"{th['chosen']:.3f} ({th['rule']})"],
            ["at chosen", f"target {th['chosen_result']['targeted']}, reach {th['chosen_result']['churners_reached']} churners, profit {_money(th['chosen_result']['profit'])}"],
            ["best on test (hindsight)", f"{th['best_on_test']['threshold']:.2f}, profit {_money(th['best_on_test']['profit'])}"],
            ["target everyone", f"profit {_money(th['target_everyone']['profit'])}"]]))
        if ev.get("coefficients"):
            rows = [[r["feature"], _f(r["recovered"]), _f(r["true"]) if r["true"] is not None else "n/a", _f(r["standardized"])] for r in ev["coefficients"]]
            ic = ev["intercept"]
            rows.append(["(intercept)", _f(ic["recovered"]), _f(ic["true"]) if ic["true"] is not None else "n/a", ""])
            out.append(("Coefficients: recovered vs true (raw feature scale)", ["feature", "recovered", "true", "standardized"], rows))
        if ev.get("importance"):
            imp = sorted(ev["importance"].items(), key=lambda kv: -kv[1])
            out.append(("Feature importance", ["feature", "share"], [[k, _pct(v)] for k, v in imp]))
    cmp_rows = report.get("comparison")
    if cmp_rows:
        out.append(("Model comparison (test)", ["model", "ROC AUC", "PR AUC", "log loss", "Brier raw", "Brier calibrated", "top-decile lift"],
                    [[r["model"], _f(r["roc_auc"]), _f(r["pr_auc"]), _f(r["log_loss"]), _f(r["brier_raw"]), _f(r["brier_calibrated"]), f"{r['top_decile_lift']:.2f}"] for r in cmp_rows]))
    lk = report.get("leakage")
    if lk:
        out.append(("Leakage: columns", ["column", "status", "max AUC", "reasons"],
                    [[c["column"], c["status"], _f(c["max_auc"], 3), "; ".join(c["reasons"]) or "-"] for c in lk["columns"]]))
        out.append(("Leakage: event types", ["event type", "count", "after churn", "status"],
                    [[e["event_type"], e["count"], e["after_churn"], e["status"]] for e in lk["events"]]))
        pit = lk["point_in_time"]
        out.append(("Leakage: point-in-time recheck", f"{pit['checked_rows']} rows recomputed from events cut at the snapshot, {pit['mismatches']} mismatches ({pit['status']})."))
    return out


def to_text(report: dict) -> str:
    parts = [report.get("title", "churn-lab report")]
    for sec in _sections(report):
        parts.append("")
        parts.append(sec[0])
        parts.append("=" * len(sec[0]))
        parts.append(sec[1] if len(sec) == 2 else _text_table(sec[1], sec[2]))
    return "\n".join(parts) + "\n"


def to_markdown(report: dict) -> str:
    parts = [f"# {report.get('title', 'churn-lab report')}", "", f"Generated by churn-lab {__version__}. Synthetic data only."]
    for sec in _sections(report):
        parts += ["", f"## {sec[0]}", ""]
        parts.append(sec[1] if len(sec) == 2 else _md_table(sec[1], sec[2]))
    return "\n".join(parts) + "\n"


def to_json(report: dict) -> str:
    return json.dumps(report, indent=2) + "\n"


def to_csv(report: dict) -> str:
    """Long format: section, key, value. Easy to load into a spreadsheet."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["section", "key", "value"])
    for sec in _sections(report):
        if len(sec) == 2:
            w.writerow([sec[0], "note", sec[1]])
            continue
        title, headers, rows = sec
        for r in rows:
            for h, v in zip(headers[1:], r[1:]):
                w.writerow([title, f"{r[0]}|{h}", v])
    return buf.getvalue()


def render(report: dict, fmt: str) -> str:
    return {"text": to_text, "md": to_markdown, "json": to_json, "csv": to_csv, "html": to_html}[fmt](report)


# ---------------------------------------------------------------- HTML

CSS = """
:root {
  --wall: #cdb9a3; --wall-2: #e9ddcf; --wood: #6b4a33; --wood-2: #8a6447; --floor: #b89a80; --glow: #fff6e6; --leaf: #6f7f52; --sofa-1: #4a3a30; --sofa-2: #2c221c;
  --ink: #2a2019; --ink-2: rgba(42, 32, 25, .66); --ink-3: rgba(42, 32, 25, .40);
  --glass: rgba(255, 250, 244, .20); --glass-edge: rgba(255, 255, 255, .55); --card: rgba(255, 252, 248, .52); --card-hi: rgba(255, 255, 255, .78); --solidcard: rgba(255, 252, 248, .84);
  --shadow: rgba(70, 40, 20, .22);
  --me: #e2583a; --good: #1f9a72; --good-bg: rgba(31, 154, 114, .14); --bad: #c8452c; --bad-bg: rgba(226, 88, 58, .14); --warn: #a8670f; --warn-bg: rgba(200, 130, 20, .15);
  --blue: #3b6ea8; --solid: #2a2019; --solid-fg: #fbf5ee; --orb-hi: #fff; --orb-lo: #3f6532;
  --f-ui: "Onest", "Segoe UI", system-ui, -apple-system, sans-serif; --f-num: "Geist Mono", "Cascadia Mono", ui-monospace, Consolas, monospace;
  --r-lg: 28px; --r-md: 18px; --r-pill: 999px;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --wall: #2a1f19; --wall-2: #3b2c22; --wood: #1d140e; --wood-2: #33241a; --floor: #241a14; --glow: #ffb867; --leaf: #2f3a24;
  --ink: #f6ece2; --ink-2: rgba(246, 236, 226, .70); --ink-3: rgba(246, 236, 226, .42);
  --glass: rgba(34, 24, 18, .32); --glass-edge: rgba(255, 255, 255, .14); --card: rgba(48, 36, 28, .55); --card-hi: rgba(70, 54, 42, .75); --solidcard: rgba(40, 30, 23, .90);
  --shadow: rgba(0, 0, 0, .45); --me: #ff7a55; --good: #4fd1a1; --good-bg: rgba(79, 209, 161, .14); --bad: #ff8a6a; --bad-bg: rgba(255, 122, 85, .16); --warn: #f0b45a; --warn-bg: rgba(240, 180, 90, .15);
  --blue: #8db8ea; --solid: #f6ece2; --solid-fg: #2a2019; color-scheme: dark } }
:root[data-theme="dark"] {
  --wall: #2a1f19; --wall-2: #3b2c22; --wood: #1d140e; --wood-2: #33241a; --floor: #241a14; --glow: #ffb867; --leaf: #2f3a24;
  --ink: #f6ece2; --ink-2: rgba(246, 236, 226, .70); --ink-3: rgba(246, 236, 226, .42);
  --glass: rgba(34, 24, 18, .32); --glass-edge: rgba(255, 255, 255, .14); --card: rgba(48, 36, 28, .55); --card-hi: rgba(70, 54, 42, .75); --solidcard: rgba(40, 30, 23, .90);
  --shadow: rgba(0, 0, 0, .45); --me: #ff7a55; --good: #4fd1a1; --good-bg: rgba(79, 209, 161, .14); --bad: #ff8a6a; --bad-bg: rgba(255, 122, 85, .16); --warn: #f0b45a; --warn-bg: rgba(240, 180, 90, .15);
  --blue: #8db8ea; --solid: #f6ece2; --solid-fg: #2a2019; color-scheme: dark }
* { box-sizing: border-box }
html, body { min-height: 100%; margin: 0 }
body { background: var(--wall); color: var(--ink); font-family: var(--f-ui); font-size: 14px; line-height: 1.5; -webkit-font-smoothing: antialiased }
.num { font-family: var(--f-num); font-variant-numeric: tabular-nums; letter-spacing: -.02em }
.room { position: fixed; inset: 0; z-index: 0; overflow: hidden;
  background: radial-gradient(60% 50% at 78% 18%, var(--glow), transparent 70%), linear-gradient(180deg, var(--wall-2) 0%, var(--wall) 62%, var(--floor) 62.2%, var(--floor) 100%) }
.room i { position: absolute; display: block }
.room .panel { left: 0; top: 0; width: 13%; height: 70%; background: repeating-linear-gradient(90deg, var(--wood) 0 18px, var(--wood-2) 18px 22px) }
.room .shelf { right: 6%; top: 8%; width: 30%; height: 46%; border-radius: 6px; background: linear-gradient(180deg, var(--wood-2), var(--wood)); box-shadow: inset 0 -14px 0 rgba(0,0,0,.18) }
.room .board { right: 9%; top: 11%; width: 24%; height: 34%; border-radius: 6px; background: linear-gradient(160deg, var(--glow), var(--wall-2)); opacity: .92; overflow: hidden }
.room .board::before { content: ""; position: absolute; inset: 18% 10% 16% 12%; border-left: 3px solid var(--wood); border-bottom: 3px solid var(--wood); opacity: .55 }
.room .board::after { content: ""; position: absolute; left: 14%; right: 12%; bottom: 20%; height: 58%; background: linear-gradient(to top right, transparent 48%, var(--me) 49%, var(--me) 52%, transparent 53%); opacity: .55 }
.room .sofa { left: -4%; bottom: 8%; width: 34%; height: 22%; border-radius: 40px 40px 12px 12px; background: linear-gradient(180deg, var(--sofa-1), var(--sofa-2)) }
.room .lamp { left: 26%; top: 18%; width: 160px; height: 160px; border-radius: 50%; background: radial-gradient(circle, var(--glow) 0%, transparent 65%) }
.room .plant { right: 2%; bottom: 14%; width: 120px; height: 240px; border-radius: 60px 60px 20px 20px; background: radial-gradient(ellipse at 50% 30%, var(--leaf), transparent 70%) }
.room .table { left: 40%; bottom: 4%; width: 26%; height: 9%; border-radius: 50%; background: radial-gradient(ellipse, var(--wood-2), var(--wood) 70%, transparent 72%) }
.glass { background: var(--glass); -webkit-backdrop-filter: blur(26px) saturate(150%); backdrop-filter: blur(26px) saturate(150%);
  border: 1px solid var(--glass-edge); box-shadow: inset 0 1px 0 var(--glass-edge), 0 24px 60px -20px var(--shadow) }
.card { background: var(--card); border: 1px solid var(--glass-edge); border-radius: var(--r-md); box-shadow: inset 0 1px 0 var(--glass-edge);
  transition: transform .25s cubic-bezier(.2,.8,.2,1), background .25s }
.card.lift:hover { transform: translateY(-4px); background: var(--card-hi) }
.card.solid-read { background: var(--solidcard) }
.app { position: relative; z-index: 1; max-width: 1180px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px;
  padding-block: 18px 110px; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)) }
.bar { display: flex; align-items: center; gap: 12px; padding: 7px 8px; border-radius: var(--r-pill) }
.who { display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 13px; white-space: nowrap }
.who b { width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center; background: var(--solid); color: var(--solid-fg); font-size: 11px; letter-spacing: .04em }
.mid { flex: 1; min-width: 0; display: flex; align-items: center; gap: 8px; max-width: 460px; margin: 0 auto; padding: 7px 14px; border-radius: var(--r-pill); background: var(--card); font-size: 13px; color: var(--ink-2); overflow: hidden; white-space: nowrap; text-overflow: ellipsis }
.mid .orb { flex: none; width: 14px; height: 14px; border-radius: 50%; background: radial-gradient(circle at 35% 35%, var(--orb-hi), var(--me) 55%, var(--orb-lo)) }
.chip { font-size: 12px; padding: 6px 12px; border-radius: var(--r-pill); background: var(--card); white-space: nowrap; color: var(--ink-2) }
.theme { font: inherit; font-size: 12px; border: 0; cursor: pointer; padding: 6px 12px; border-radius: var(--r-pill); background: var(--solid); color: var(--solid-fg); white-space: nowrap }
.stage { border-radius: var(--r-lg); padding: clamp(18px, 3vw, 30px); min-height: 60vh }
.head { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 12px; margin-bottom: 20px }
h1 { margin: 0; font-size: clamp(24px, 3.4vw, 32px); font-weight: 600; letter-spacing: -.025em; text-wrap: balance }
.sub { margin: 4px 0 0; color: var(--ink-2); max-width: 70ch }
.tag { font-family: var(--f-num); font-size: 11px; padding: 7px 12px; border-radius: var(--r-pill); background: var(--solid); color: var(--solid-fg); white-space: nowrap }
.view { animation: unfrost .45s cubic-bezier(.2,.8,.2,1) both; display: flex; flex-direction: column; gap: 14px }
.view[hidden] { display: none }
@keyframes unfrost { from { filter: blur(14px); opacity: .25; transform: scale(.985) } to { filter: none; opacity: 1; transform: none } }
.tiles { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px }
.tile { padding: 16px 18px; display: flex; flex-direction: column; gap: 6px; min-width: 0 }
.tile .lbl { font-size: 12px; color: var(--ink-2); display: flex; align-items: center; gap: 6px }
.tile .big { font-size: 28px; font-weight: 500; white-space: nowrap }
.tile .big small { font-size: 15px; opacity: .55 }
.tile.solid { background: var(--solid); color: var(--solid-fg); border-color: transparent }
.tile.solid .lbl, .tile.solid .note { color: inherit; opacity: .78 }
.note { font-size: 12px; color: var(--ink-2) }
.pill { display: inline-flex; align-items: center; gap: 4px; font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: var(--r-pill); width: fit-content; white-space: nowrap }
.pill.good { background: var(--good-bg); color: var(--good) }
.pill.bad { background: var(--bad-bg); color: var(--bad) }
.pill.warn { background: var(--warn-bg); color: var(--warn) }
.pill.flat { background: var(--card); color: var(--ink-2) }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 380px), 1fr)); gap: 14px }
.panel-card { padding: 18px 20px; min-width: 0 }
.panel-card h2 { margin: 0 0 8px; font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 6px; flex-wrap: wrap }
.panel-card p { margin: 0 0 10px; max-width: 72ch }
.panel-card p:last-child { margin-bottom: 0 }
.legend { display: flex; gap: 14px; font-size: 12px; color: var(--ink-2); flex-wrap: wrap; margin: 2px 0 8px }
.legend span { display: inline-flex; align-items: center; gap: 6px }
.legend .sw { width: 14px; height: 4px; border-radius: 2px; background: var(--c) }
table { width: 100%; border-collapse: collapse; font-size: 13px }
th { text-align: left; font-weight: 500; color: var(--ink-2); font-size: 12px; padding: 0 10px 10px; white-space: nowrap }
td { padding: 8px 10px; border-top: 1px solid var(--glass-edge); vertical-align: top }
tbody tr:hover td { background: var(--card) }
td.n, th.n { text-align: right; white-space: nowrap }
.scroll { overflow-x: auto }
.scroll table { min-width: 420px }
.steps { margin: 0; padding-left: 20px; display: flex; flex-direction: column; gap: 8px; max-width: 74ch }
.flow { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; counter-reset: s }
.flow div { padding: 12px 14px; font-size: 12.5px; line-height: 1.45 }
.flow b { display: block; font-size: 13px; margin-bottom: 2px }
.flow div::before { counter-increment: s; content: counter(s); font-family: var(--f-num); font-size: 11px; color: var(--me); display: block; margin-bottom: 4px }
.hint { font-size: 11.5px; color: var(--ink-3); margin-top: 10px }
.chart { width: 100%; height: auto; display: block }
.chart .grid { stroke: var(--ink-3); stroke-opacity: .35; stroke-width: 1 }
.chart .ax { stroke: var(--ink-2); stroke-width: 1.2 }
.chart .tick { fill: var(--ink-2); font: 11px var(--f-num) }
.chart .lab { fill: var(--ink-2); font: 12px var(--f-ui) }
.chart .diag { stroke: var(--ink-3); stroke-dasharray: 5 5; stroke-width: 1.4 }
.chart .ref { stroke: var(--ink-2); stroke-dasharray: 4 4; stroke-width: 1.2 }
.chart .mark { stroke: var(--good); stroke-width: 2 }
.chart .line { fill: none; stroke-width: 2.6; stroke-linejoin: round; stroke-linecap: round }
.chart .s1 { stroke: var(--me) } .chart .s2 { stroke: var(--blue) } .chart .s3 { stroke: var(--good) } .chart .s4 { stroke: var(--warn) }
.chart .dot { stroke-width: 2; fill: var(--card-hi) }
.chart .bar { fill: var(--blue); opacity: .85 } .chart .bar.hi { fill: var(--me); opacity: 1 }
.fc { display: grid; grid-template-columns: minmax(130px, 200px) minmax(0, 1fr) auto; column-gap: 14px; row-gap: 6px; align-items: center }
.fc .name { font-size: 13px }
.ftrack { position: relative; height: 18px; border-radius: 6px }
.ftrack::before { content: ""; position: absolute; inset: 7px 0 auto; height: 4px; background: var(--ink-3); opacity: .25; border-radius: 4px }
.ftrack .fill { position: absolute; left: 0; top: 3px; height: 12px; border-radius: 0 4px 4px 0; background: var(--c) }
.fc .val { font-size: 12px; text-align: right }
[data-tip] { cursor: help }
.i { flex: none; display: inline-grid; place-items: center; width: 15px; height: 15px; border-radius: 50%; font-size: 10px; font-weight: 700; line-height: 1;
  border: 1px solid currentColor; opacity: .7; font-family: var(--f-ui) }
.i:hover, .i:focus-visible { opacity: 1 }
.tip { position: fixed; z-index: 30; left: 0; top: 0; max-width: min(300px, calc(100vw - 24px)); padding: 11px 13px; border-radius: 14px;
  background: var(--solid); color: var(--solid-fg); font-size: 12.5px; line-height: 1.5; box-shadow: 0 14px 34px -10px var(--shadow);
  pointer-events: none; opacity: 0; transform: translateY(4px); transition: opacity .15s, transform .15s }
.tip.on { opacity: 1; transform: none }
.tip .t { display: block; font-weight: 600; margin-bottom: 3px }
.dock { position: fixed; z-index: 5; left: 50%; transform: translateX(-50%); bottom: calc(16px + env(safe-area-inset-bottom, 0px));
  display: flex; gap: 4px; padding: 6px; border-radius: var(--r-pill); max-width: calc(100vw - 24px); overflow-x: auto }
.dock button { font: inherit; font-size: 13px; font-weight: 500; color: var(--ink-2); background: transparent; border: 0; padding: 9px 15px; border-radius: var(--r-pill); cursor: pointer; transition: background .2s, color .2s; white-space: nowrap }
.dock button:hover { color: var(--ink) }
.dock button[aria-current="page"] { background: var(--card-hi); color: var(--ink); box-shadow: 0 4px 14px -6px var(--shadow) }
button:focus-visible, [tabindex]:focus-visible { outline: 2px solid var(--me); outline-offset: 2px }
@media (prefers-reduced-motion: reduce) { .view { animation: none } .card, .tip, .dock button { transition: none } .card.lift:hover { transform: none } }
@media (max-width: 960px) { .tiles { grid-template-columns: repeat(2, minmax(0, 1fr)) } .bar .chip { display: none } }
@media (max-width: 520px) { .who span { display: none } .tile .big { font-size: 22px } .dock button { padding: 9px 11px; font-size: 12.5px }
  .fc { grid-template-columns: minmax(0, 1fr) auto } .fc .name { grid-column: 1 / -1 } }
"""

TIPS = {
    "auc": "ROC AUC: the chance a random churner gets a higher score than a random stayer. 0.5 is a coin flip, 1.0 is perfect. Ties count one half.",
    "prauc": "PR AUC (average precision): how precise the ranking is across all recall levels. A random ranking scores the churn base rate.",
    "brier": "Brier score: mean squared gap between predicted probability and what happened (0 or 1). Lower is better.",
    "lift": "Top-decile lift: churn rate among the 10% highest-scored customers divided by the overall churn rate.",
    "thr": "Offer a retention deal when calibrated churn probability is at least offer cost / (save rate x saved value). Picked before looking at test results.",
    "split": "Time-based split: the model learns from earlier snapshots and is scored on later ones, as it would be used in practice.",
    "rel": "Reliability curve: each dot is a tenth of the test customers, grouped by predicted churn. On the dashed line, predicted churn equals observed churn.",
    "gains": "Cumulative gains: share of all churners you reach by contacting the top x% of customers by score. The dashed line is random targeting.",
    "trap": "Columns copied from a CRM export taken after the outcome. The checker should flag them, and should leave the real features alone.",
    "pit": "Point-in-time: every feature uses only events dated before the snapshot. The recheck recomputes sample rows from a cut event log.",
    "coef": "Coefficients on the raw feature scale. True values are the ones the generator used. Non-drivers have a true value of 0.",
}


def _info(key: str) -> str:
    return f'<span class="i" data-tip="{key}" tabindex="0" aria-label="What does this mean?">?</span>'


def _table(headers: list[str], rows: list[list], numeric: set[int] | None = None) -> str:
    numeric = numeric or set()
    th = "".join(f'<th class="{"n" if i in numeric else ""}">{escape(h)}</th>' for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(f'<td class="{"n num" if i in numeric else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _status_pill(status: str) -> str:
    cls = {"fail": "bad", "warn": "warn", "ok": "good"}[status]
    return f'<span class="pill {cls}">{escape(status)}</span>'


def _overview(r: dict) -> str:
    ev = r["evaluation"]
    raw_b, cal_b = ev["raw"]["brier"], ev["calibrated"]["brier"]
    better = cal_b < raw_b
    th = ev["threshold"]
    roc = line_chart([{"name": f"{ev['model']} ({ev['calibration']})", "points": ev["roc"], "cls": "s1"}] +
                     [{"name": n, "points": pts, "cls": c} for n, pts, c in r.get("extra_roc", [])],
                     "false positive rate", "true positive rate", "ROC curve")
    legend = f'<span><i class="sw" style="--c:var(--me)"></i>{escape(ev["model"])}</span>' + "".join(
        f'<span><i class="sw" style="--c:var({"--blue" if c == "s2" else "--good"})"></i>{escape(n)}</span>' for n, _, c in r.get("extra_roc", []))
    cmp_html = ""
    if r.get("comparison"):
        cmp_html = _table(["model", "ROC AUC", "PR AUC", "log loss", "Brier raw", "Brier cal.", "top lift"],
                          [[escape(c["model"]), f"{c['roc_auc']:.3f}", f"{c['pr_auc']:.3f}", f"{c['log_loss']:.4f}", f"{c['brier_raw']:.4f}",
                            f"{c['brier_calibrated']:.4f}", f"{c['top_decile_lift']:.2f}"] for c in r["comparison"]], {1, 2, 3, 4, 5, 6})
    return f"""
<div class="head"><div><h1>Which customers are about to leave?</h1>
<p class="sub">{escape(ev['model'])} model scored on {ev['n_test']:,} later customer-snapshots it never saw ({ev['test_positives']} churned, base rate {ev['base_rate']:.1%}). Synthetic data with a known cause, so the recovered drivers can be checked against the truth.</p></div>
<span class="tag">test from {escape(ev['test_from'])}</span></div>
<div class="tiles">
<div class="card lift tile solid"><span class="lbl">ROC AUC {_info('auc')}</span><span class="big num">{ev['calibrated']['roc_auc']:.3f}</span><span class="note">0.5 = coin flip</span></div>
<div class="card lift tile"><span class="lbl">PR AUC {_info('prauc')}</span><span class="big num">{ev['calibrated']['pr_auc']:.3f}</span><span class="pill flat">random = {ev['base_rate']:.3f}</span></div>
<div class="card lift tile"><span class="lbl">Brier {_info('brier')}</span><span class="big num">{cal_b:.4f}</span><span class="pill {'good' if better else 'flat'}">raw {raw_b:.4f}, {('better' if better else 'no gain')} after {escape(ev['calibration'])}</span></div>
<div class="card lift tile"><span class="lbl">Top-decile lift {_info('lift')}</span><span class="big num">{ev['top_decile_lift']:.2f}<small>x</small></span><span class="pill good">{ev['deciles'][0]['cum_gain']:.0%} of churners in top 10%</span></div>
<div class="card lift tile"><span class="lbl">Offer threshold {_info('thr')}</span><span class="big num">{th['chosen']:.0%}</span><span class="pill {'good' if th['chosen_result']['profit'] > 0 else 'bad'}">profit {_money(th['chosen_result']['profit'])}</span></div>
</div>
<div class="grid2">
<section class="card panel-card"><h2>ROC curve {_info('auc')}</h2><div class="legend">{legend}<span><i class="sw" style="--c:var(--ink-3)"></i>random</span></div>{roc}</section>
<section class="card panel-card solid-read"><h2>Models on the same test rows {_info('split')}</h2>{cmp_html}
<p class="hint">The constant model predicts the training base rate for everyone: the floor every model must beat.</p></section>
</div>"""


def _calibration(r: dict) -> str:
    ev = r["evaluation"]
    raw_pts = [(b["mean_pred"], b["observed"], f"raw bin {b['lo']:.3f}-{b['hi']:.3f}: predicted {b['mean_pred']:.1%}, observed {b['observed']:.1%}, n={b['n']}") for b in ev["calibration_raw"]]
    cal_pts = [(b["mean_pred"], b["observed"], f"calibrated bin {b['lo']:.3f}-{b['hi']:.3f}: predicted {b['mean_pred']:.1%}, observed {b['observed']:.1%}, n={b['n']}") for b in ev["calibration_cal"]]
    top = max([p[0] for p in raw_pts + cal_pts] + [p[1] for p in raw_pts + cal_pts] + [0.1])
    top = min(1.0, math.ceil((top + 0.02) / 0.2) * 0.2)
    chart = line_chart([{"name": "raw", "points": raw_pts, "cls": "s2"}, {"name": "calibrated", "points": cal_pts, "cls": "s1"}],
                       "mean predicted churn", "observed churn", "Reliability curve", x_range=(0, top), y_range=(0, top), markers=True)
    rows = [[f"{b['lo']:.3f} to {b['hi']:.3f}", f"{b['n']:,}", f"{b['mean_pred']:.1%}", f"{b['observed']:.1%}"] for b in ev["calibration_cal"]]
    met = [[m, f"{ev['raw'][m]:.4f}", f"{ev['calibrated'][m]:.4f}"] for m in ("brier", "log_loss", "ece")]
    return f"""
<div class="head"><div><h1>Do the probabilities mean what they say?</h1>
<p class="sub">A {escape(ev['calibration'])} calibrator was fit on the last training snapshot ({escape(str(ev['calibration_snapshot']))}), held out from model fitting, then applied to the test rows.</p></div>
<span class="tag">{escape(ev['calibration'])}</span></div>
<div class="grid2">
<section class="card panel-card"><h2>Reliability curve {_info('rel')}</h2><div class="legend"><span><i class="sw" style="--c:var(--blue)"></i>raw</span><span><i class="sw" style="--c:var(--me)"></i>calibrated</span><span><i class="sw" style="--c:var(--ink-3)"></i>perfect</span></div>{chart}</section>
<section class="card panel-card solid-read"><h2>Calibrated bins (test, equal-count)</h2>{_table(['predicted range', 'customers', 'mean predicted', 'observed'], rows, {1, 2, 3})}
<h2 style="margin-top:16px">Before and after</h2>{_table(['metric', 'raw', 'calibrated'], met, {1, 2})}
<p class="hint">ECE: expected calibration error, the customer-weighted mean gap between predicted and observed churn across bins.</p></section>
</div>"""


def _lift(r: dict) -> str:
    ev = r["evaluation"]
    dec = ev["deciles"]
    gains = [(0.0, 0.0)] + [(d["cum_share"], d["cum_gain"]) for d in dec]
    gchart = line_chart([{"name": "model", "points": gains, "cls": "s1"}], "share of customers contacted (by score)", "share of churners reached",
                        "Cumulative gains")
    bchart = bar_chart([d["lift"] for d in dec], [str(d["decile"]) for d in dec], "decile (1 = highest scores)", "lift", "Lift by decile", ref=1.0,
                       tips=[f"decile {d['decile']}: {d['positives']} of {d['n']} churned ({d['rate']:.1%}), lift {d['lift']:.2f}" for d in dec])
    rows = [[d["decile"], f"{d['n']:,}", d["positives"], f"{d['rate']:.1%}", f"{d['lift']:.2f}", f"{d['cum_gain']:.1%}"] for d in dec]
    return f"""
<div class="head"><div><h1>How much better than calling at random?</h1>
<p class="sub">Customers ranked by calibrated score and cut into ten equal groups. The top group holds {dec[0]['positives']} churners, {dec[0]['lift']:.2f} times the average rate.</p></div>
<span class="tag">top 10% reach {dec[0]['cum_gain']:.0%}</span></div>
<div class="grid2">
<section class="card panel-card"><h2>Cumulative gains {_info('gains')}</h2>{gchart}</section>
<section class="card panel-card"><h2>Lift by decile {_info('lift')}</h2>{bchart}</section>
</div>
<section class="card panel-card solid-read"><h2>Decile table</h2>{_table(['decile', 'customers', 'churners', 'rate', 'lift', 'cumulative gain'], rows, {1, 2, 3, 4, 5})}</section>"""


def _threshold(r: dict) -> str:
    ev = r["evaluation"]
    th, c = ev["threshold"], ev["costs"]
    chart = profit_chart(ev["cost_curve"], th["chosen"], "Expected profit by threshold")
    rows = [
        ["chosen (break-even, set before testing)", f"{th['chosen']:.3f}", f"{th['chosen_result']['targeted']:,}", th["chosen_result"]["churners_reached"], _money(th["chosen_result"]["profit"])],
        ["best on test (hindsight)", f"{th['best_on_test']['threshold']:.2f}", f"{th['best_on_test']['targeted']:,}", th["best_on_test"]["churners_reached"], _money(th["best_on_test"]["profit"])],
        ["offer to everyone", "0", f"{th['target_everyone']['targeted']:,}", th["target_everyone"]["churners_reached"], _money(th["target_everyone"]["profit"])],
        ["offer to nobody", "-", "0", 0, "0"],
    ]
    return f"""
<div class="head"><div><h1>Who should get a retention offer?</h1>
<p class="sub">An offer costs {c['offer_cost']:g}. A churner who gets one stays with probability {c['save_rate']:g} and is then worth {c['saved_value']:g}. With calibrated probabilities the offer pays when p is above {th['chosen']:.1%}.</p></div>
<span class="tag">threshold {th['chosen']:.1%}</span></div>
<div class="grid2">
<section class="card panel-card"><h2>Expected profit by threshold {_info('thr')}</h2>{chart}</section>
<section class="card panel-card solid-read"><h2>Policies on the test rows</h2>{_table(['policy', 'threshold', 'offers', 'churners reached', 'profit'], rows, {1, 2, 3, 4})}
<p class="hint">Profit = churners reached x save rate x saved value - offers x offer cost. The hindsight row is shown for comparison only.</p></section>
</div>"""


def _drivers(r: dict) -> str:
    ev = r["evaluation"]
    parts = []
    if ev.get("coefficients"):
        rows = []
        for c in ev["coefficients"]:
            t = c["true"]
            if t is None:
                verdict = '<span class="pill flat">no truth</span>'
            elif t == 0:
                verdict = '<span class="pill good">near 0</span>' if abs(c["standardized"]) < 0.1 else '<span class="pill warn">picked up</span>'
            else:
                same = (c["recovered"] > 0) == (t > 0)
                close = abs(c["recovered"] - t) <= 0.35 * abs(t)
                verdict = '<span class="pill good">close</span>' if same and close else ('<span class="pill warn">right sign</span>' if same else '<span class="pill bad">wrong sign</span>')
            rows.append([escape(c["feature"]), f"{c['recovered']:+.3f}", "n/a" if t is None else f"{t:+.3f}", f"{c['standardized']:+.3f}", verdict])
        ic = ev["intercept"]
        rows.append(["(intercept)", f"{ic['recovered']:+.3f}", "n/a" if ic["true"] is None else f"{ic['true']:+.3f}", "", ""])
        parts.append(f'<section class="card panel-card solid-read"><h2>Recovered vs true coefficients {_info("coef")}</h2>'
                     f'{_table(["feature", "recovered", "true", "standardized", "verdict"], rows, {1, 2, 3})}'
                     '<p class="hint">"close" means right sign and within 35% of the true value.</p></section>')
    imp = sorted(ev.get("importance", {}).items(), key=lambda kv: -kv[1])
    if imp:
        top = imp[0][1] or 1.0
        bars = "".join(f'<div class="name">{escape(k)}</div><div class="ftrack"><i class="fill" style="width:{v / top * 100:.1f}%;--c:var(--me)"></i></div><div class="val num">{v:.1%}</div>' for k, v in imp)
        what = "share of absolute standardized weight" if ev.get("coefficients") else "share of total split gain"
        parts.append(f'<section class="card panel-card"><h2>Feature importance</h2><p class="note">{what}</p><div class="fc">{bars}</div></section>')
    for name, imp2 in r.get("extra_importance", {}).items():
        items = sorted(imp2.items(), key=lambda kv: -kv[1])
        top = items[0][1] or 1.0
        bars = "".join(f'<div class="name">{escape(k)}</div><div class="ftrack"><i class="fill" style="width:{v / top * 100:.1f}%;--c:var(--blue)"></i></div><div class="val num">{v:.1%}</div>' for k, v in items)
        parts.append(f'<section class="card panel-card"><h2>{escape(name)} importance</h2><p class="note">share of total split gain</p><div class="fc">{bars}</div></section>')
    return f"""
<div class="head"><div><h1>Did the model find the real causes?</h1>
<p class="sub">The generator draws churn from a known logistic formula, so each fitted coefficient can be checked against the value that produced the data.</p></div>
<span class="tag">{escape(ev['model'])}</span></div>
<div class="grid2">{''.join(parts)}</div>"""


def _leakage(r: dict) -> str:
    lk = r.get("leakage")
    if not lk:
        return '<div class="head"><div><h1>Leakage</h1><p class="sub">No leakage check in this report.</p></div></div>'
    rows = [[escape(c["column"]), _status_pill(c["status"]), escape(c["kind"]), "n/a" if c["max_auc"] is None else f"{c['max_auc']:.3f}",
             escape("; ".join(c["reasons"]) or "-")] for c in lk["columns"]]
    erows = [[escape(e["event_type"]), _status_pill(e["status"]), f"{e['count']:,}", f"{e['share_after_churn']:.0%}", escape("; ".join(e["reasons"]) or "-")] for e in lk["events"]]
    pit = lk["point_in_time"]
    n_fail = len(lk["failed_columns"])
    return f"""
<div class="head"><div><h1>Would this model cheat?</h1>
<p class="sub">The feature table was joined with every column of a CRM export taken after the outcome, the way a rushed analysis might. The checker scores each column alone, overall and inside each snapshot.</p></div>
<span class="tag">{n_fail} column(s) failed</span></div>
<section class="card panel-card solid-read"><h2>Columns {_info('trap')}</h2>{_table(['column', 'status', 'type', 'max AUC', 'reasons'], rows, {3})}</section>
<div class="grid2">
<section class="card panel-card solid-read"><h2>Event types</h2>{_table(['event type', 'status', 'count', 'after churn', 'reasons'], erows, {2, 3})}</section>
<section class="card panel-card"><h2>Point-in-time recheck {_info('pit')}</h2><p><span class="pill {'good' if pit['status'] == 'ok' else 'bad'}">{escape(pit['status'])}</span></p>
<p>{pit['checked_rows']} rows recomputed from an event log cut at each row's snapshot date: {pit['mismatches']} mismatches.</p>
<p class="note">Events dated on or after the snapshot date are never read. Tests also inject a sentinel event after the snapshot and check that no feature moves.</p></section>
</div>"""


def _about(r: dict) -> str:
    truth = r.get("truth") or {}
    formula = ""
    if truth:
        terms = " ".join(f"{'+' if v >= 0 else '-'} {abs(v):g} x {escape(k)}" for k, v in truth["coefficients"].items())
        formula = f'<p class="num" style="font-size:12.5px">logit P(churn in 30 days) = {truth["intercept"]:g} {terms} + u, u ~ N(0, {truth["frailty_sd"]:g})</p>'
    return f"""
<div class="head"><div><h1>How this was made, and its limits</h1>
<p class="sub">Every number here comes from synthetic data and from-scratch models in the Python standard library.</p></div>
<span class="tag">churn-lab {__version__}</span></div>
<div class="flow">
<div class="card"><b>Generate</b>Seeded customers with plans, usage, tickets and payments. Churn drawn from a known formula.</div>
<div class="card"><b>Snapshot</b>Every 30 days, features from events strictly before the snapshot date.</div>
<div class="card"><b>Split by time</b>Early snapshots fit the model, the next one fits the calibrator, the last three test it.</div>
<div class="card"><b>Score</b>AUC, PR AUC, log loss, Brier, reliability, lift, gains.</div>
<div class="card"><b>Decide</b>Offer threshold from costs, not from the test set.</div>
</div>
<div class="grid2">
<section class="card panel-card solid-read"><h2>Ground truth</h2>{formula}
<p>u is an unobserved per-customer frailty. Because frail customers leave early, long-tenure survivors are less frail than average, so the fitted tenure effect can come out stronger than the true one. That is selection, not a bug.</p></section>
<section class="card panel-card solid-read"><h2>Limits</h2><ol class="steps">
<li>The generator and the models share one author. Recovering the drivers shows the method works on data built to fit it, not that it predicts real churn.</li>
<li>Real event logs have late-arriving rows, backfills and changing definitions. The point-in-time rule here assumes event dates are true.</li>
<li>The cost model is a sketch: one offer price, one save rate, no offer fatigue or cannibalization.</li>
<li>The leakage checker finds the traps it was designed around. A subtle leak that only nudges AUC will pass it.</li>
</ol></section>
</div>"""


JS = """
const TIPS = __TIPS__;
const tip = document.getElementById("tip");
const SEL = "[data-tip]";
let tipFor = null;
function showTip(el) {
  const t = TIPS[el.dataset.tip]; if (!t) return hideTip();
  tipFor = el; tip.textContent = t; tip.classList.add("on");
  const r = el.getBoundingClientRect(), b = tip.getBoundingClientRect(), pad = 12;
  let left = Math.max(pad, Math.min(r.left + r.width / 2 - b.width / 2, innerWidth - b.width - pad));
  let top = r.top - b.height - 10; if (top < pad) top = Math.min(r.bottom + 10, innerHeight - b.height - pad);
  tip.style.left = left + "px"; tip.style.top = Math.max(pad, top) + "px";
}
function hideTip() { tipFor = null; tip.classList.remove("on") }
document.addEventListener("pointerover", e => { if (e.pointerType !== "mouse") return; const el = e.target.closest(SEL); if (el && el !== tipFor) showTip(el); else if (!el && tipFor) hideTip() });
document.addEventListener("click", e => { const el = e.target.closest(SEL); if (el) { el === tipFor && e.pointerType !== "mouse" ? hideTip() : showTip(el) } else hideTip() });
document.addEventListener("focusin", e => { const el = e.target.closest(SEL); if (el && e.target === el) showTip(el) });
document.addEventListener("focusout", hideTip);
document.addEventListener("keydown", e => { if (e.key === "Escape") hideTip() });
addEventListener("scroll", hideTip, {passive: true});
const views = [...document.querySelectorAll(".view")], buttons = [...document.querySelectorAll(".dock button")];
function show(name, keepHash) {
  hideTip();
  const cur = views.some(v => v.dataset.view === name) ? name : views[0].dataset.view;
  views.forEach(v => v.hidden = v.dataset.view !== cur);
  buttons.forEach(b => b.dataset.view === cur ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current"));
  if (!keepHash) { try { history.replaceState(null, "", location.search + "#" + cur) } catch (_) {} scrollTo({top: 0}) }
}
buttons.forEach(b => b.addEventListener("click", () => show(b.dataset.view)));
addEventListener("hashchange", () => show(location.hash.slice(1), true));
const root = document.documentElement, toggle = document.getElementById("theme");
function isDark() { return root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches }
function label() { toggle.textContent = isDark() ? "Light" : "Dark"; toggle.setAttribute("aria-label", "Switch to " + (isDark() ? "light" : "dark") + " theme") }
let saved = null; try { saved = localStorage.getItem("churn-lab-theme") } catch (_) {}
const q = new URLSearchParams(location.search).get("theme");
if (q === "dark" || q === "light") root.dataset.theme = q; else if (saved) root.dataset.theme = saved;
toggle.addEventListener("click", () => { root.dataset.theme = isDark() ? "light" : "dark"; try { localStorage.setItem("churn-lab-theme", root.dataset.theme) } catch (_) {} label() });
label();
show(location.hash.slice(1), true);
"""

VIEWS = [("overview", "Overview", _overview), ("calibration", "Calibration", _calibration), ("lift", "Lift", _lift),
         ("threshold", "Threshold", _threshold), ("drivers", "Drivers", _drivers), ("leakage", "Leakage", _leakage), ("about", "About", _about)]


def to_html(report: dict) -> str:
    ev = report["evaluation"]
    ds = report.get("dataset", {})
    chip = f"synthetic, {ds.get('customers', '?')} customers, seed {ds.get('seed', '?')}" if ds else "synthetic data"
    views = "".join(f'<section class="view" data-view="{key}" aria-label="{escape(label)}"{"" if i == 0 else " hidden"}>{fn(report)}</section>'
                    for i, (key, label, fn) in enumerate(VIEWS))
    current = ' aria-current="page"'
    dock = "".join(f'<button type="button" data-view="{key}"{current if i == 0 else ""}>{escape(label)}</button>' for i, (key, label, _) in enumerate(VIEWS))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Churn Lab Report</title>
<style>{CSS}</style>
</head>
<body>
<div class="room" aria-hidden="true"><i class="panel"></i><i class="shelf"></i><i class="board"></i><i class="lamp"></i><i class="sofa"></i><i class="plant"></i><i class="table"></i></div>
<div class="app">
<header class="bar glass">
<div class="who"><b>CL</b><span>churn-lab</span></div>
<div class="mid"><span class="orb" aria-hidden="true"></span>{escape(report.get('title', 'Churn scoring report'))}: {escape(ev['model'])}, test from {escape(ev['test_from'])}</div>
<span class="chip">{escape(chip)}</span>
<button type="button" class="theme" id="theme">Dark</button>
</header>
<main class="stage glass" id="stage">{views}</main>
</div>
<nav class="dock glass" aria-label="Views">{dock}</nav>
<div class="tip" id="tip" role="tooltip"></div>
<script>{JS.replace('__TIPS__', json.dumps(TIPS))}</script>
</body>
</html>
"""
