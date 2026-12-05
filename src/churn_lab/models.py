"""Models written from scratch with the standard library only.

* :class:`LogisticRegression`: L2-regularized, fit by Newton's method (IRLS) on
  standardized features; coefficients are reported back on the raw scale.
* :class:`GradientBoostedStumps`: depth-1 trees on logistic loss with Newton leaf
  values, histogram split search and optional row subsampling.
* :class:`ConstantModel`: the base rate, the floor every model must beat.
"""

from __future__ import annotations

import math
import random

from .util import sigmoid


def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve ``a x = b`` by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-14:
            raise ValueError("singular matrix")
        m[col], m[piv] = m[piv], m[col]
        pivot_row = m[col]
        for r in range(col + 1, n):
            f = m[r][col] / pivot_row[col]
            if f:
                row = m[r]
                for c in range(col, n + 1):
                    row[c] -= f * pivot_row[c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def _column_stats(X: list[list[float]]) -> tuple[list[float], list[float]]:
    n, d = len(X), len(X[0])
    mu = [sum(row[j] for row in X) / n for j in range(d)]
    sd = []
    for j in range(d):
        var = sum((row[j] - mu[j]) ** 2 for row in X) / n
        sd.append(math.sqrt(var) if var > 1e-12 else 1.0)
    return mu, sd


class ConstantModel:
    kind = "constant"

    def __init__(self) -> None:
        self.rate = 0.5
        self.features: list[str] = []

    def fit(self, X, y, features=None):
        self.features = list(features or [])
        self.rate = (sum(y) + 0.5) / (len(y) + 1.0)
        return self

    def predict_proba(self, X) -> list[float]:
        return [self.rate] * len(X)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "rate": self.rate, "features": self.features}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.rate, m.features = d["rate"], d["features"]
        return m


class LogisticRegression:
    kind = "logistic"

    def __init__(self, l2: float = 1.0, max_iter: int = 50, tol: float = 1e-8) -> None:
        self.l2, self.max_iter, self.tol = l2, max_iter, tol
        self.features: list[str] = []
        self.mu: list[float] = []
        self.sd: list[float] = []
        self.w: list[float] = []  # [intercept, standardized weights...]
        self.n_iter = 0

    def fit(self, X: list[list[float]], y: list[int], features: list[str] | None = None) -> LogisticRegression:
        """Minimize ``sum(log loss) + l2/2 * ||w||^2`` (intercept not penalized)."""
        d = len(X[0])
        self.features = list(features or [f"x{j}" for j in range(d)])
        self.mu, self.sd = _column_stats(X)
        Z = [[1.0] + [(row[j] - self.mu[j]) / self.sd[j] for j in range(d)] for row in X]
        k = d + 1
        w = [0.0] * k
        rate = min(max(sum(y) / len(y), 1e-6), 1 - 1e-6)
        w[0] = math.log(rate / (1 - rate))
        for it in range(1, self.max_iter + 1):
            grad = [self.l2 * w[j] if j else 0.0 for j in range(k)]
            hess = [[0.0] * k for _ in range(k)]
            for zi, yi in zip(Z, y):
                p = sigmoid(sum(a * b for a, b in zip(w, zi)))
                r, h = p - yi, max(p * (1 - p), 1e-12)
                for a in range(k):
                    za = zi[a]
                    grad[a] += r * za
                    hz = h * za
                    row = hess[a]
                    for b in range(a + 1):
                        row[b] += hz * zi[b]
            for a in range(k):
                for b in range(a):
                    hess[b][a] = hess[a][b]
                if a:
                    hess[a][a] += self.l2
                hess[a][a] += 1e-10
            step = solve(hess, grad)
            w = [wi - si for wi, si in zip(w, step)]
            self.n_iter = it
            if max(abs(s) for s in step) < self.tol:
                break
        self.w = w
        return self

    def decision(self, row: list[float]) -> float:
        return self.w[0] + sum(self.w[j + 1] * (row[j] - self.mu[j]) / self.sd[j] for j in range(len(row)))

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        return [sigmoid(self.decision(row)) for row in X]

    @property
    def coefficients(self) -> dict[str, float]:
        """Weights on the raw (unstandardized) feature scale."""
        return {f: self.w[j + 1] / self.sd[j] for j, f in enumerate(self.features)}

    @property
    def standardized(self) -> dict[str, float]:
        return {f: self.w[j + 1] for j, f in enumerate(self.features)}

    @property
    def intercept(self) -> float:
        return self.w[0] - sum(self.w[j + 1] * self.mu[j] / self.sd[j] for j in range(len(self.features)))

    def importance(self) -> dict[str, float]:
        total = sum(abs(v) for v in self.standardized.values()) or 1.0
        return {f: abs(v) / total for f, v in self.standardized.items()}

    def to_dict(self) -> dict:
        return {"kind": self.kind, "l2": self.l2, "features": self.features, "mu": self.mu, "sd": self.sd, "w": self.w, "n_iter": self.n_iter}

    @classmethod
    def from_dict(cls, d):
        m = cls(l2=d["l2"])
        m.features, m.mu, m.sd, m.w, m.n_iter = d["features"], d["mu"], d["sd"], d["w"], d.get("n_iter", 0)
        return m


class GradientBoostedStumps:
    kind = "boosted_stumps"

    def __init__(self, n_rounds: int = 150, learning_rate: float = 0.1, n_bins: int = 32, min_leaf: int = 20,
                 l2: float = 1.0, subsample: float = 0.8, seed: int = 0) -> None:
        self.n_rounds, self.learning_rate, self.n_bins = n_rounds, learning_rate, n_bins
        self.min_leaf, self.l2, self.subsample, self.seed = min_leaf, l2, subsample, seed
        self.features: list[str] = []
        self.base = 0.0
        self.stumps: list[tuple[int, float, float, float]] = []  # (feature, threshold, left, right)
        self.gain: list[float] = []

    @staticmethod
    def _thresholds(values: list[float], n_bins: int) -> list[float]:
        uniq = sorted(set(values))
        if len(uniq) <= n_bins:
            return [(a + b) / 2 for a, b in zip(uniq, uniq[1:])]
        svals = sorted(values)
        cuts = sorted({svals[int(len(svals) * q / n_bins)] for q in range(1, n_bins)})
        return [c for c in cuts if c > uniq[0]]

    def fit(self, X: list[list[float]], y: list[int], features: list[str] | None = None) -> GradientBoostedStumps:
        n, d = len(X), len(X[0])
        self.features = list(features or [f"x{j}" for j in range(d)])
        rng = random.Random(self.seed)
        # bin b of feature j holds values v with thr[b-1] < v <= thr[b]; split "x <= thr[b]" puts bins 0..b left
        thr = [self._thresholds([row[j] for row in X], self.n_bins) for j in range(d)]
        bins = [[_bin_index(row[j], thr[j]) for j in range(d)] for row in X]
        rate = min(max(sum(y) / n, 1e-6), 1 - 1e-6)
        self.base = math.log(rate / (1 - rate))
        F = [self.base] * n
        self.gain = [0.0] * d
        self.stumps = []
        for _ in range(self.n_rounds):
            rows = [i for i in range(n) if rng.random() < self.subsample] if self.subsample < 1 else range(n)
            g = [0.0] * n
            h = [0.0] * n
            for i in rows:
                p = sigmoid(F[i])
                g[i], h[i] = p - y[i], p * (1 - p)
            best = None
            for j in range(d):
                nb = len(thr[j]) + 1
                if nb < 2:
                    continue
                G, H, C = [0.0] * nb, [0.0] * nb, [0] * nb
                for i in rows:
                    b = bins[i][j]
                    G[b] += g[i]
                    H[b] += h[i]
                    C[b] += 1
                gt, ht, ct = sum(G), sum(H), sum(C)
                parent = gt * gt / (ht + self.l2)
                gl = hl = 0.0
                cl = 0
                for b in range(nb - 1):
                    gl += G[b]
                    hl += H[b]
                    cl += C[b]
                    if cl < self.min_leaf or ct - cl < self.min_leaf:
                        continue
                    gr, hr = gt - gl, ht - hl
                    gain = gl * gl / (hl + self.l2) + gr * gr / (hr + self.l2) - parent
                    if best is None or gain > best[0] + 1e-12:
                        best = (gain, j, b, -gl / (hl + self.l2), -gr / (hr + self.l2))
            if best is None or best[0] <= 1e-12:
                break
            gain, j, b, left, right = best
            lr = self.learning_rate
            self.stumps.append((j, thr[j][b], lr * left, lr * right))
            self.gain[j] += gain
            for i in range(n):
                F[i] += lr * (left if bins[i][j] <= b else right)
        return self

    def decision(self, row: list[float]) -> float:
        return self.base + sum(lv if row[j] <= t else rv for j, t, lv, rv in self.stumps)

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        return [sigmoid(self.decision(row)) for row in X]

    def importance(self) -> dict[str, float]:
        total = sum(self.gain) or 1.0
        return {f: g / total for f, g in zip(self.features, self.gain)}

    def to_dict(self) -> dict:
        return {"kind": self.kind, "features": self.features, "base": self.base, "stumps": [list(s) for s in self.stumps],
                "gain": self.gain, "params": {"n_rounds": self.n_rounds, "learning_rate": self.learning_rate, "n_bins": self.n_bins,
                                              "min_leaf": self.min_leaf, "l2": self.l2, "subsample": self.subsample, "seed": self.seed}}

    @classmethod
    def from_dict(cls, d):
        m = cls(**d["params"])
        m.features, m.base, m.gain = d["features"], d["base"], d["gain"]
        m.stumps = [(int(s[0]), float(s[1]), float(s[2]), float(s[3])) for s in d["stumps"]]
        return m


def _bin_index(v: float, thresholds: list[float]) -> int:
    lo, hi = 0, len(thresholds)
    while lo < hi:  # first threshold >= v
        mid = (lo + hi) // 2
        if thresholds[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    return lo


MODEL_TYPES = {cls.kind: cls for cls in (ConstantModel, LogisticRegression, GradientBoostedStumps)}


def model_from_dict(d: dict):
    return MODEL_TYPES[d["kind"]].from_dict(d)
