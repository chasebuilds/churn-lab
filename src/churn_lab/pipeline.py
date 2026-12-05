"""Time-based split, training with a held-out calibration snapshot, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import metrics as M
from .calibration import calibrator_from_dict, make_calibrator
from .features import FEATURES, META
from .models import ConstantModel, GradientBoostedStumps, LogisticRegression, model_from_dict
from .util import to_float

DEFAULT_COSTS = {"offer_cost": 10.0, "saved_value": 200.0, "save_rate": 0.3}


def numeric_columns(rows: list[dict]) -> list[str]:
    if not rows:
        return []
    cols = []
    for col in rows[0]:
        if col in META:
            continue
        vals = [str(r[col]) for r in rows[:200]]
        if all(to_float(v) is not None for v in vals):
            cols.append(col)
    return cols


def default_features(rows: list[dict]) -> list[str]:
    """The builder's features when all are present, otherwise every numeric column."""
    if rows and all(f in rows[0] for f in FEATURES):
        return list(FEATURES)
    return numeric_columns(rows)


def matrix(rows: list[dict], features: list[str]) -> tuple[list[list[float]], list[int]]:
    X = [[float(r[f]) for f in features] for r in rows]
    y = [int(float(r["label"])) for r in rows] if rows and "label" in rows[0] else []
    return X, y


def snapshots_of(rows: list[dict]) -> list[str]:
    return sorted({str(r["snapshot_date"]) for r in rows})


def default_test_from(rows: list[dict], test_snapshots: int = 3) -> str:
    snaps = snapshots_of(rows)
    if len(snaps) < test_snapshots + 2:
        raise ValueError(f"need at least {test_snapshots + 2} snapshots for a time split, found {len(snaps)}")
    return snaps[-test_snapshots]


def time_split(rows: list[dict], test_from: str) -> tuple[list[dict], list[dict]]:
    train = [r for r in rows if str(r["snapshot_date"]) < test_from]
    test = [r for r in rows if str(r["snapshot_date"]) >= test_from]
    if not train or not test:
        raise ValueError(f"split at {test_from} leaves an empty side")
    return train, test


def make_model(kind: str, seed: int = 0, **params):
    if kind in ("lr", "logistic"):
        return LogisticRegression(**{k: v for k, v in params.items() if k in ("l2", "max_iter", "tol")})
    if kind in ("gbm", "boosted_stumps"):
        allowed = ("n_rounds", "learning_rate", "n_bins", "min_leaf", "l2", "subsample")
        return GradientBoostedStumps(seed=seed, **{k: v for k, v in params.items() if k in allowed})
    if kind == "constant":
        return ConstantModel()
    raise ValueError(f"unknown model {kind!r}")


@dataclass
class Bundle:
    model: object
    calibrator: object
    features: list[str]
    test_from: str
    fit_snapshots: list[str] = field(default_factory=list)
    calibration_snapshot: str | None = None

    def predict_raw(self, rows: list[dict]) -> list[float]:
        X, _ = matrix(rows, self.features)
        return self.model.predict_proba(X)

    def predict(self, rows: list[dict]) -> list[float]:
        return self.calibrator.transform(self.predict_raw(rows))

    def to_dict(self) -> dict:
        return {"format": "churn-lab-model/1", "features": self.features, "test_from": self.test_from,
                "fit_snapshots": self.fit_snapshots, "calibration_snapshot": self.calibration_snapshot,
                "model": self.model.to_dict(), "calibrator": self.calibrator.to_dict()}

    @classmethod
    def from_dict(cls, d: dict) -> Bundle:
        return cls(model_from_dict(d["model"]), calibrator_from_dict(d["calibrator"]), d["features"], d["test_from"],
                   d.get("fit_snapshots", []), d.get("calibration_snapshot"))


def train(rows: list[dict], kind: str = "lr", calibration: str = "platt", test_from: str | None = None,
          features: list[str] | None = None, seed: int = 0, **params) -> Bundle:
    """Fit on snapshots before ``test_from``. With calibration on, the latest
    training snapshot is held out to fit the calibrator, so it never sees the
    rows the model was fit on, nor any test rows."""
    test_from = test_from or default_test_from(rows)
    features = features or default_features(rows)
    train_rows, _ = time_split(rows, test_from)
    snaps = snapshots_of(train_rows)
    calib_snap = snaps[-1] if calibration != "none" and len(snaps) >= 2 else None
    fit_rows = [r for r in train_rows if str(r["snapshot_date"]) != calib_snap]
    X, y = matrix(fit_rows, features)
    model = make_model(kind, seed=seed, **params).fit(X, y, features)
    calibrator = make_calibrator(calibration)
    if calib_snap:
        cal_rows = [r for r in train_rows if str(r["snapshot_date"]) == calib_snap]
        _, yc = matrix(cal_rows, features)
        calibrator.fit(model.predict_proba(matrix(cal_rows, features)[0]), yc)
    return Bundle(model, calibrator, features, test_from, sorted({str(r["snapshot_date"]) for r in fit_rows}), calib_snap)


def _thin(points: list, limit: int = 200) -> list:
    if len(points) <= limit:
        return points
    step = (len(points) - 1) / (limit - 1)
    return [points[round(i * step)] for i in range(limit)]


def prob_metrics(y: list[int], p: list[float]) -> dict:
    return {"roc_auc": M.roc_auc(y, p), "pr_auc": M.pr_auc(y, p), "log_loss": M.log_loss(y, p), "brier": M.brier(y, p),
            "ece": M.expected_calibration_error(y, p)}


def evaluate(bundle: Bundle, rows: list[dict], costs: dict | None = None, truth: dict | None = None) -> dict:
    costs = {**DEFAULT_COSTS, **(costs or {})}
    _, test = time_split(rows, bundle.test_from)
    _, y = matrix(test, bundle.features)
    raw = bundle.predict_raw(test)
    cal = bundle.calibrator.transform(raw)
    base_rate = sum(y) / len(y)
    be = M.break_even_threshold(costs["offer_cost"], costs["saved_value"], costs["save_rate"])
    curve = M.cost_curve(y, cal, costs["offer_cost"], costs["saved_value"], costs["save_rate"])
    best = max(curve, key=lambda r: r["profit"])
    chosen = M.profit_at(y, cal, be, costs["offer_cost"], costs["saved_value"], costs["save_rate"])
    target_all = M.profit_at(y, cal, 0.0, costs["offer_cost"], costs["saved_value"], costs["save_rate"])
    dec = M.deciles(y, cal)
    out = {
        "model": bundle.model.kind,
        "calibration": bundle.calibrator.kind,
        "features": bundle.features,
        "test_from": bundle.test_from,
        "fit_snapshots": bundle.fit_snapshots,
        "calibration_snapshot": bundle.calibration_snapshot,
        "n_test": len(y),
        "test_positives": sum(y),
        "base_rate": base_rate,
        "raw": prob_metrics(y, raw),
        "calibrated": prob_metrics(y, cal),
        "baseline": {"log_loss": M.log_loss(y, [base_rate] * len(y)), "brier": M.brier(y, [base_rate] * len(y))},
        "roc": [list(p[:2]) for p in _thin(M.roc_curve(y, cal))],
        "calibration_raw": M.calibration_table(y, raw, strategy="quantile"),
        "calibration_cal": M.calibration_table(y, cal, strategy="quantile"),
        "deciles": dec,
        "top_decile_lift": dec[0]["lift"],
        "costs": costs,
        "threshold": {
            "chosen": be,
            "rule": "break-even on calibrated probability: offer_cost / (save_rate * saved_value)",
            "chosen_result": chosen,
            "best_on_test": best,
            "target_everyone": target_all,
        },
        "cost_curve": curve,
        "importance": bundle.model.importance() if hasattr(bundle.model, "importance") else {},
    }
    if isinstance(bundle.model, LogisticRegression):
        coefs = bundle.model.coefficients
        true = (truth or {}).get("coefficients", {})
        out["coefficients"] = [
            {"feature": f, "recovered": coefs[f], "standardized": bundle.model.standardized[f],
             "true": true.get(f, 0.0) if truth else None}
            for f in bundle.features
        ]
        out["intercept"] = {"recovered": bundle.model.intercept, "true": truth.get("intercept") if truth else None}
    return out


def compare(rows: list[dict], bundles: dict[str, Bundle]) -> list[dict]:
    out = []
    for name, b in bundles.items():
        _, test = time_split(rows, b.test_from)
        _, y = matrix(test, b.features)
        raw = b.predict_raw(test)
        cal = b.calibrator.transform(raw)
        auc = M.roc_auc(y, cal) if len(set(cal)) > 1 else 0.5
        out.append({"model": name, "roc_auc": auc, "pr_auc": M.pr_auc(y, cal), "log_loss": M.log_loss(y, cal),
                    "brier_raw": M.brier(y, raw), "brier_calibrated": M.brier(y, cal), "top_decile_lift": M.deciles(y, cal)[0]["lift"]})
    return out
