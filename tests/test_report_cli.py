import csv
import json
import re

import pytest

from churn_lab import __version__
from churn_lab.cli import main, run_demo
from churn_lab.report import FORMATS, render
from churn_lab.svg import bar_chart, line_chart


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    return out, run_demo(out, customers=300, periods=8, seed=5)


def test_demo_writes_every_format(demo):
    out, _ = demo
    for name in ("report.html", "report.md", "report.json", "report.csv", "report.txt", "features.csv", "model_lr.json",
                 "model_gbm.json", "customers.csv", "events.csv", "truth.json"):
        assert (out / name).stat().st_size > 0, name


def test_demo_report_content(demo):
    _, rep = demo
    names = [c["model"] for c in rep["comparison"]]
    assert names == ["constant (base rate)", "logistic + platt", "boosted stumps + isotonic"]
    assert set(rep["leakage"]["failed_columns"]) == {"cancellation_reason", "last_activity_date", "winback_emails_sent"}


def test_html_is_self_contained(demo):
    html = (demo[0] / "report.html").read_text(encoding="utf-8")
    assert not re.search(r"https?://", html)
    assert not re.search(r"\ssrc\s*=", html) and "<link" not in html and "@import" not in html
    assert html.count("<svg") >= 5


def test_html_has_themes_toggle_and_reduced_motion(demo):
    html = (demo[0] / "report.html").read_text(encoding="utf-8")
    assert "prefers-color-scheme: dark" in html and ':root[data-theme="dark"]' in html
    assert "prefers-reduced-motion: reduce" in html
    assert 'id="theme"' in html and "backdrop-filter" in html
    for view in ("overview", "calibration", "lift", "threshold", "drivers", "leakage", "about"):
        assert f'data-view="{view}"' in html


def test_markdown_and_text_and_csv(demo):
    _, rep = demo
    md = render(rep, "md")
    assert md.startswith("# ") and "| decile |" in md and "Recovered" not in md.split("## Dataset")[0]
    assert "Coefficients: recovered vs true" in render(rep, "text")
    rows = list(csv.reader(render(rep, "csv").splitlines()))
    assert rows[0] == ["section", "key", "value"] and len(rows) > 50
    assert json.loads(render(rep, "json"))["evaluation"]["model"] == "logistic"
    assert set(FORMATS) == {"text", "md", "json", "csv", "html"}


def test_svg_helpers():
    svg = line_chart([{"name": "m", "points": [(0, 0), (0.5, 0.8), (1, 1)], "cls": "s1"}], "x", "y", "ROC")
    assert svg.startswith("<svg") and 'aria-label="ROC"' in svg and "<path" in svg
    bars = bar_chart([4.4, 1.2, 0.3], ["1", "2", "3"], "d", "lift", "Lift", ref=1.0)
    assert bars.count("<rect") == 3 and "random = 1" in bars


def _run(argv, capsys):
    code = main([str(a) for a in argv])
    return code, capsys.readouterr()


def test_cli_full_flow(tmp_path, capsys):
    data = tmp_path / "data"
    code, out = _run(["generate", "--customers", 250, "--periods", 7, "--seed", 2, "--out", data], capsys)
    assert code == 0 and "customers: 250" in out.out
    feats = tmp_path / "f.csv"
    code, out = _run(["features", "--events", data / "events.csv", "--customers", data / "customers.csv",
                      "--truth", data / "truth.json", "--out", feats], capsys)
    assert code == 0 and "rows:" in out.out
    model = tmp_path / "m.json"
    code, out = _run(["train", "--features", feats, "--model", "lr", "--calibration", "isotonic", "--out", model, "--format", "json"], capsys)
    assert code == 0 and json.loads(out.out)["calibration"] == "isotonic"
    code, out = _run(["evaluate", "--features", feats, "--model", model, "--truth", data / "truth.json", "--format", "json"], capsys)
    ev = json.loads(out.out)["evaluation"]
    assert 0.5 < ev["calibrated"]["roc_auc"] <= 1
    html = tmp_path / "r.html"
    code, _ = _run(["evaluate", "--features", feats, "--model", model, "--format", "html", "--out", html], capsys)
    assert html.read_text(encoding="utf-8").startswith("<!doctype html>")
    scores = tmp_path / "s.csv"
    code, _ = _run(["score", "--features", feats, "--model", model, "--out", scores], capsys)
    srows = list(csv.DictReader(scores.open(encoding="utf-8")))
    assert srows[0]["rank"] == "1" and float(srows[0]["churn_probability"]) >= float(srows[-1]["churn_probability"])
    code, out = _run(["score", "--features", feats, "--model", model, "--format", "json"], capsys)
    assert json.loads(out.out)["threshold"] == pytest.approx(1 / 6)


def test_cli_gbm_and_score_stdout(small_data, tmp_path, capsys):
    d = small_data["dir"]
    feats = tmp_path / "f.csv"
    _run(["features", "--events", d / "events.csv", "--customers", d / "customers.csv", "--start", "2024-01-01", "--count", 8, "--out", feats], capsys)
    model = tmp_path / "g.json"
    code, out = _run(["train", "--features", feats, "--model", "gbm", "--rounds", 15, "--out", model], capsys)
    assert code == 0 and "boosted_stumps" in out.out
    code, out = _run(["score", "--features", feats, "--model", model], capsys)
    assert out.out.splitlines()[0] == "customer_id,snapshot_date,raw_score,churn_probability,rank,offer"


def test_cli_leakage_strict_and_formats(small_data, capsys):
    d = small_data["dir"]
    base = ["leakage", "--events", d / "events.csv", "--customers", d / "customers.csv", "--start", "2024-01-01", "--count", 8]
    code, out = _run([*base, "--format", "json"], capsys)
    rep = json.loads(out.out)
    assert code == 0 and "cancellation_reason" in rep["failed_columns"]
    code, out = _run([*base, "--strict"], capsys)
    assert code == 2 and "target-derived" in out.out
    code, out = _run([*base, "--format", "md"], capsys)
    assert "## Leakage: columns" in out.out


def test_cli_leakage_on_clean_table_passes(small_data, tmp_path, capsys):
    d = small_data["dir"]
    feats = tmp_path / "clean.csv"
    _run(["features", "--events", d / "events.csv", "--customers", d / "customers.csv", "--start", "2024-01-01", "--count", 8, "--out", feats], capsys)
    code, out = _run(["leakage", "--events", d / "events.csv", "--customers", d / "customers.csv", "--features", feats, "--strict", "--format", "json"], capsys)
    assert code == 0 and json.loads(out.out)["failed_columns"] == []


def test_cli_features_include_all(small_data, tmp_path, capsys):
    d = small_data["dir"]
    feats = tmp_path / "wide.csv"
    _run(["features", "--events", d / "events.csv", "--customers", d / "customers.csv",
          "--snapshots", "2024-03-01,2024-03-31", "--include", "all", "--out", feats], capsys)
    header = feats.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "cancellation_reason" in header and "region" in header


def test_cli_demo_text(tmp_path, capsys):
    code, out = _run(["demo", "--out", tmp_path / "d", "--customers", 250, "--periods", 7, "--seed", 1], capsys)
    assert code == 0 and "ROC AUC" in out.out and "leakage: failed" in out.out


def test_cli_errors(capsys):
    with pytest.raises(SystemExit):
        main(["leakage", "--events", "e.csv", "--customers", "c.csv"])
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out
