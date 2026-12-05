"""Inline SVG charts. Colors come from CSS classes so light and dark themes both work."""

from __future__ import annotations

import math
from html import escape

W, H = 520, 340
PAD_L, PAD_R, PAD_T, PAD_B = 52, 16, 14, 42


def _fmt(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".") if abs(v - round(v)) > 1e-9 else str(int(round(v)))


def _frame(x0, x1, y0, y1, xlabel, ylabel, xticks, yticks, xfmt=None, yfmt=None):
    pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B
    sx = lambda v: PAD_L + (v - x0) / (x1 - x0) * pw  # noqa: E731
    sy = lambda v: PAD_T + ph - (v - y0) / (y1 - y0) * ph  # noqa: E731
    xfmt = xfmt or _fmt
    yfmt = yfmt or _fmt
    parts = []
    for t in yticks:
        parts.append(f'<line class="grid" x1="{PAD_L}" x2="{W - PAD_R}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>')
        parts.append(f'<text class="tick" x="{PAD_L - 8}" y="{sy(t) + 4:.1f}" text-anchor="end">{escape(yfmt(t))}</text>')
    for t in xticks:
        parts.append(f'<text class="tick" x="{sx(t):.1f}" y="{H - PAD_B + 18}" text-anchor="middle">{escape(xfmt(t))}</text>')
    parts.append(f'<line class="ax" x1="{PAD_L}" x2="{W - PAD_R}" y1="{PAD_T + ph}" y2="{PAD_T + ph}"/>')
    parts.append(f'<line class="ax" x1="{PAD_L}" x2="{PAD_L}" y1="{PAD_T}" y2="{PAD_T + ph}"/>')
    parts.append(f'<text class="lab" x="{PAD_L + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">{escape(xlabel)}</text>')
    parts.append(f'<text class="lab" transform="translate(13 {PAD_T + ph / 2:.1f}) rotate(-90)" text-anchor="middle">{escape(ylabel)}</text>')
    return sx, sy, parts


def _wrap(parts: list[str], label: str) -> str:
    return (f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{escape(label)}">{"".join(parts)}</svg>')


def _path(points, sx, sy) -> str:
    return "M" + " L".join(f"{sx(x):.1f} {sy(y):.1f}" for x, y, *_ in points)


def line_chart(series: list[dict], xlabel: str, ylabel: str, label: str, diagonal: bool = True,
               x_range=(0.0, 1.0), y_range=(0.0, 1.0), markers: bool = False) -> str:
    """``series``: dicts with ``name``, ``points`` [(x, y)], ``cls`` (s1..s4)."""
    x0, x1 = x_range
    y0, y1 = y_range
    ticks = [x0 + (x1 - x0) * k / 4 for k in range(5)]
    yt = [y0 + (y1 - y0) * k / 4 for k in range(5)]
    pct = lambda v: f"{v:.0%}" if x1 <= 1 else _fmt(v)  # noqa: E731
    sx, sy, parts = _frame(x0, x1, y0, y1, xlabel, ylabel, ticks, yt, pct, lambda v: f"{v:.0%}" if y1 <= 1 else _fmt(v))
    if diagonal:
        parts.append(f'<line class="diag" x1="{sx(x0):.1f}" y1="{sy(y0):.1f}" x2="{sx(min(x1, y1)):.1f}" y2="{sy(min(x1, y1)):.1f}"/>')
    for s in series:
        parts.append(f'<path class="line {s["cls"]}" d="{_path(s["points"], sx, sy)}"><title>{escape(s["name"])}</title></path>')
        if markers:
            for x, y, *rest in s["points"]:
                tip = rest[0] if rest else f"{s['name']}: predicted {x:.1%}, observed {y:.1%}"
                parts.append(f'<circle class="dot {s["cls"]}" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4"><title>{escape(tip)}</title></circle>')
    return _wrap(parts, label)


def bar_chart(values: list[float], labels: list[str], xlabel: str, ylabel: str, label: str, ref: float | None = None,
              tips: list[str] | None = None) -> str:
    peak = max(max(values), ref or 0) * 1.05 or 1.0
    step = next(s for s in (0.25, 0.5, 1, 2, 5, 10, 25, 50, 100, 1e9) if peak / s <= 6)
    top = math.ceil(peak / step) * step
    n = len(values)
    yt = [step * k for k in range(int(round(top / step)) + 1)]
    sx, sy, parts = _frame(0, n, 0, top, xlabel, ylabel, [], yt, yfmt=lambda v: f"{v:g}")
    bw = (W - PAD_L - PAD_R) / n
    for i, v in enumerate(values):
        x = PAD_L + i * bw + bw * 0.15
        tip = tips[i] if tips else f"{labels[i]}: {v:.2f}"
        parts.append(f'<rect class="bar{" hi" if i == 0 else ""}" x="{x:.1f}" y="{sy(v):.1f}" width="{bw * 0.7:.1f}" '
                     f'height="{sy(0) - sy(v):.1f}" rx="4"><title>{escape(tip)}</title></rect>')
        parts.append(f'<text class="tick" x="{x + bw * 0.35:.1f}" y="{H - PAD_B + 18}" text-anchor="middle">{escape(labels[i])}</text>')
    if ref is not None:
        parts.append(f'<line class="ref" x1="{PAD_L}" x2="{W - PAD_R}" y1="{sy(ref):.1f}" y2="{sy(ref):.1f}"/>')
        parts.append(f'<text class="tick" x="{W - PAD_R}" y="{sy(ref) - 6:.1f}" text-anchor="end">random = {ref:g}</text>')
    return _wrap(parts, label)


def profit_chart(curve: list[dict], chosen: float, label: str) -> str:
    xs = [r["threshold"] for r in curve]
    ys = [r["profit"] for r in curve]
    lo, hi = min(min(ys), 0.0), max(max(ys), 1.0)
    span = hi - lo
    lo, hi = lo - span * 0.05, hi + span * 0.08
    yt = [lo + (hi - lo) * k / 4 for k in range(5)]
    sx, sy, parts = _frame(0, 1, lo, hi, "threshold on calibrated probability", "expected profit",
                           [0, 0.25, 0.5, 0.75, 1], yt, lambda v: f"{v:.0%}", lambda v: f"{v:,.0f}")
    parts.append(f'<line class="ref" x1="{PAD_L}" x2="{W - PAD_R}" y1="{sy(0):.1f}" y2="{sy(0):.1f}"/>')
    parts.append(f'<path class="line s1" d="{_path(list(zip(xs, ys)), sx, sy)}"><title>profit by threshold</title></path>')
    parts.append(f'<line class="mark" x1="{sx(chosen):.1f}" x2="{sx(chosen):.1f}" y1="{PAD_T}" y2="{H - PAD_B}"/>')
    parts.append(f'<text class="tick" x="{sx(chosen) + 6:.1f}" y="{PAD_T + 12}">chosen {chosen:.0%}</text>')
    return _wrap(parts, label)
