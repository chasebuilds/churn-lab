"""Ranking, probability and business metrics. Pure Python, ties handled explicitly."""

from __future__ import annotations

import math

from .util import clip_prob


def _check(y: list[int], scores: list[float]) -> tuple[int, int]:
    if len(y) != len(scores):
        raise ValueError("y and scores differ in length")
    pos = sum(1 for v in y if v)
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        raise ValueError("need at least one positive and one negative")
    return pos, neg


def average_ranks(values: list[float]) -> list[float]:
    """1-based ranks; tied values share the mean of their positions."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def roc_auc(y: list[int], scores: list[float]) -> float:
    """Mann-Whitney U / (P * N). A tied positive-negative pair counts one half."""
    pos, neg = _check(y, scores)
    ranks = average_ranks(scores)
    rank_sum = sum(r for r, v in zip(ranks, y) if v)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def _threshold_groups(y: list[int], scores: list[float]):
    """Yield (threshold, tp, fp) after including every score >= threshold, highest first."""
    pairs = sorted(zip(scores, y), key=lambda t: -t[0])
    tp = fp = 0
    i = 0
    while i < len(pairs):
        s = pairs[i][0]
        while i < len(pairs) and pairs[i][0] == s:
            if pairs[i][1]:
                tp += 1
            else:
                fp += 1
            i += 1
        yield s, tp, fp


def roc_curve(y: list[int], scores: list[float]) -> list[tuple[float, float, float]]:
    """Points ``(fpr, tpr, threshold)`` from (0, 0) to (1, 1); one point per distinct score."""
    pos, neg = _check(y, scores)
    pts = [(0.0, 0.0, math.inf)]
    for s, tp, fp in _threshold_groups(y, scores):
        pts.append((fp / neg, tp / pos, s))
    return pts


def pr_auc(y: list[int], scores: list[float]) -> float:
    """Average precision: sum over distinct thresholds of (recall gain) * precision."""
    pos, _ = _check(y, scores)
    ap, prev_recall = 0.0, 0.0
    for _, tp, fp in _threshold_groups(y, scores):
        recall = tp / pos
        ap += (recall - prev_recall) * (tp / (tp + fp))
        prev_recall = recall
    return ap


def pr_curve(y: list[int], scores: list[float]) -> list[tuple[float, float, float]]:
    pos, _ = _check(y, scores)
    return [(tp / pos, tp / (tp + fp), s) for s, tp, fp in _threshold_groups(y, scores)]


def log_loss(y: list[int], probs: list[float], eps: float = 1e-15) -> float:
    if not y:
        raise ValueError("empty input")
    total = 0.0
    for yi, p in zip(y, probs):
        p = clip_prob(p, eps)
        total -= math.log(p) if yi else math.log(1 - p)
    return total / len(y)


def brier(y: list[int], probs: list[float]) -> float:
    if not y:
        raise ValueError("empty input")
    return sum((p - yi) ** 2 for yi, p in zip(y, probs)) / len(y)


def calibration_table(y: list[int], probs: list[float], n_bins: int = 10, strategy: str = "uniform") -> list[dict]:
    """Reliability table.

    ``uniform``: equal-width bins on [0, 1] (the last includes 1.0); empty bins
    are skipped. ``quantile``: equal-count bins by predicted probability, so
    every point rests on about the same number of customers. ``lo`` and ``hi``
    are the bin edges (uniform) or the smallest and largest prediction (quantile).
    """
    if strategy == "uniform":
        bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
        for yi, p in zip(y, probs):
            bins[min(int(p * n_bins), n_bins - 1)].append((p, yi))
        edges = [(b / n_bins, (b + 1) / n_bins) for b in range(n_bins)]
    elif strategy == "quantile":
        pairs = sorted(zip(probs, y))
        n = len(pairs)
        bins = [pairs[round(n * b / n_bins):round(n * (b + 1) / n_bins)] for b in range(n_bins)]
        edges = [(blk[0][0], blk[-1][0]) if blk else (0.0, 0.0) for blk in bins]
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    out = []
    for b, items in enumerate(bins):
        if not items:
            continue
        n = len(items)
        out.append({
            "bin": b,
            "lo": edges[b][0],
            "hi": edges[b][1],
            "n": n,
            "mean_pred": sum(p for p, _ in items) / n,
            "observed": sum(v for _, v in items) / n,
        })
    return out


def expected_calibration_error(y: list[int], probs: list[float], n_bins: int = 10) -> float:
    table = calibration_table(y, probs, n_bins)
    total = sum(r["n"] for r in table)
    return sum(r["n"] * abs(r["mean_pred"] - r["observed"]) for r in table) / total


def deciles(y: list[int], scores: list[float], groups: int = 10) -> list[dict]:
    """Rank by score (high first, ties kept in input order) and cut into equal groups.

    ``lift`` is the group's churn rate over the overall rate; ``cum_gain`` is the
    share of all churners caught by targeting this group and every group above it.
    """
    n = len(y)
    if n < groups:
        raise ValueError("fewer rows than groups")
    total_pos = sum(y)
    base = total_pos / n
    order = sorted(range(n), key=lambda i: -scores[i])
    out, cum_pos, start = [], 0, 0
    for g in range(groups):
        end = round(n * (g + 1) / groups)
        idx = order[start:end]
        pos = sum(y[i] for i in idx)
        cum_pos += pos
        rate = pos / len(idx)
        out.append({
            "decile": g + 1,
            "n": len(idx),
            "positives": pos,
            "rate": rate,
            "lift": rate / base if base else 0.0,
            "cum_share": end / n,
            "cum_gain": cum_pos / total_pos if total_pos else 0.0,
            "min_score": scores[idx[-1]],
            "max_score": scores[idx[0]],
        })
        start = end
    return out


def profit_at(y: list[int], probs: list[float], threshold: float, offer_cost: float, saved_value: float, save_rate: float) -> dict:
    """Target everyone with ``p >= threshold``.

    Each offer costs ``offer_cost``; a targeted churner is saved with probability
    ``save_rate`` and is then worth ``saved_value``. Non-churners take the offer
    and are worth nothing extra.
    """
    targeted = tp = 0
    for yi, p in zip(y, probs):
        if p >= threshold:
            targeted += 1
            tp += yi
    return {"threshold": threshold, "targeted": targeted, "churners_reached": tp,
            "profit": tp * save_rate * saved_value - targeted * offer_cost}


def break_even_threshold(offer_cost: float, saved_value: float, save_rate: float) -> float:
    """With calibrated p, an offer pays when p * save_rate * saved_value > offer_cost."""
    return offer_cost / (save_rate * saved_value)


def cost_curve(y, probs, offer_cost, saved_value, save_rate, steps: int = 100) -> list[dict]:
    return [profit_at(y, probs, t / steps, offer_cost, saved_value, save_rate) for t in range(steps + 1)]
