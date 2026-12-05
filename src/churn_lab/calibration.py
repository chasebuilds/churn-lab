"""Post-hoc probability calibration: Platt scaling and isotonic regression (PAV)."""

from __future__ import annotations

import math

from .util import logit, sigmoid


class PlattScaler:
    """``p' = sigmoid(a * logit(p) + b)``, fit by Newton's method.

    Targets are smoothed as in the original Platt method: positives become (N+ + 1)/(N+ + 2)
    and negatives 1/(N- + 2), which keeps the fit finite on separable data.
    """

    kind = "platt"

    def __init__(self) -> None:
        self.a, self.b = 1.0, 0.0

    def fit(self, probs: list[float], y: list[int], max_iter: int = 100) -> PlattScaler:
        z = [logit(p) for p in probs]
        n_pos = sum(y)
        n_neg = len(y) - n_pos
        t_pos, t_neg = (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0)
        t = [t_pos if yi else t_neg for yi in y]

        def loss(a: float, b: float) -> float:
            total = 0.0
            for zi, ti in zip(z, t):
                s = a * zi + b
                # log(1 + e^s) - t * s, written to avoid overflow
                total += (s if s > 0 else 0.0) + math.log1p(math.exp(-abs(s))) - ti * s
            return total

        a, b = 1.0, 0.0
        current = loss(a, b)
        for _ in range(max_iter):
            g_a = g_b = h_aa = h_ab = h_bb = 0.0
            for zi, ti in zip(z, t):
                p = sigmoid(a * zi + b)
                r, w = p - ti, max(p * (1 - p), 1e-12)
                g_a += r * zi
                g_b += r
                h_aa += w * zi * zi
                h_ab += w * zi
                h_bb += w
            h_aa += 1e-9
            h_bb += 1e-9
            det = h_aa * h_bb - h_ab * h_ab
            if abs(det) < 1e-18:
                break
            da = (h_bb * g_a - h_ab * g_b) / det
            db = (h_aa * g_b - h_ab * g_a) / det
            step = 1.0
            while step > 1e-8:  # backtracking: Newton overshoots on very overconfident scores
                na, nb = a - step * da, b - step * db
                trial = loss(na, nb)
                if trial <= current:
                    break
                step /= 2
            else:
                break
            a, b, improvement = na, nb, current - trial
            current = trial
            if improvement < 1e-12 or (abs(step * da) < 1e-10 and abs(step * db) < 1e-10):
                break
        self.a, self.b = a, b
        return self

    def transform(self, probs: list[float]) -> list[float]:
        return [sigmoid(self.a * logit(p) + self.b) for p in probs]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "a": self.a, "b": self.b}

    @classmethod
    def from_dict(cls, d):
        c = cls()
        c.a, c.b = d["a"], d["b"]
        return c


class IsotonicCalibrator:
    """Monotone step function fit by pool-adjacent-violators.

    Prediction interpolates linearly between block centers and is flat beyond
    the ends. Output is clipped to ``[eps, 1 - eps]`` so log loss stays finite.
    """

    kind = "isotonic"

    def __init__(self, eps: float = 1e-4) -> None:
        self.eps = eps
        self.x: list[float] = []
        self.y: list[float] = []

    def fit(self, probs: list[float], y: list[int]) -> IsotonicCalibrator:
        pairs = sorted(zip(probs, y))
        # merge tied x first so equal scores always get one value
        blocks: list[list[float]] = []  # [sum_y, weight, sum_x]
        for x, yi in pairs:
            if blocks and blocks[-1][2] / blocks[-1][1] == x:
                blocks[-1][0] += yi
                blocks[-1][1] += 1
                blocks[-1][2] += x
            else:
                blocks.append([float(yi), 1.0, x])
        stack: list[list[float]] = []
        for blk in blocks:
            stack.append(blk)
            while len(stack) > 1 and stack[-2][0] / stack[-2][1] >= stack[-1][0] / stack[-1][1]:
                top = stack.pop()
                stack[-1] = [stack[-1][0] + top[0], stack[-1][1] + top[1], stack[-1][2] + top[2]]
        self.x = [b[2] / b[1] for b in stack]
        self.y = [b[0] / b[1] for b in stack]
        return self

    def _one(self, p: float) -> float:
        xs, ys = self.x, self.y
        if p <= xs[0]:
            v = ys[0]
        elif p >= xs[-1]:
            v = ys[-1]
        else:
            lo, hi = 0, len(xs) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if xs[mid] <= p:
                    lo = mid
                else:
                    hi = mid
            span = xs[hi] - xs[lo]
            v = ys[lo] + (ys[hi] - ys[lo]) * ((p - xs[lo]) / span if span else 0.0)
        return min(max(v, self.eps), 1 - self.eps)

    def transform(self, probs: list[float]) -> list[float]:
        return [self._one(p) for p in probs]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "eps": self.eps, "x": self.x, "y": self.y}

    @classmethod
    def from_dict(cls, d):
        c = cls(d.get("eps", 1e-4))
        c.x, c.y = d["x"], d["y"]
        return c


class IdentityCalibrator:
    kind = "none"

    def fit(self, probs, y):
        return self

    def transform(self, probs):
        return list(probs)

    def to_dict(self):
        return {"kind": self.kind}

    @classmethod
    def from_dict(cls, d):
        return cls()


CALIBRATORS = {c.kind: c for c in (PlattScaler, IsotonicCalibrator, IdentityCalibrator)}


def calibrator_from_dict(d: dict):
    return CALIBRATORS[d["kind"]].from_dict(d)


def make_calibrator(kind: str):
    if kind not in CALIBRATORS:
        raise ValueError(f"unknown calibration {kind!r}; choose from {sorted(CALIBRATORS)}")
    return CALIBRATORS[kind]()

