"""Capture docs/*.png from the HTML report with headless Microsoft Edge.

Usage:
    python scripts/screenshots.py --report docs/example-report.html --out docs --profile <temp dir>

The profile directory keeps Edge state out of your normal profile. Motion is
forced off with --force-prefers-reduced-motion so views render settled.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

SHOTS = [
    ("overview-light.png", "overview", "light", 1000),
    ("overview-dark.png", "overview", "dark", 1000),
    ("calibration.png", "calibration", "light", 1000),
    ("lift.png", "lift", "light", 1180),
    ("drivers-dark.png", "drivers", "dark", 1260),
    ("leakage.png", "leakage", "light", 1520),
]

CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/microsoft-edge",
]


def find_edge() -> str:
    for c in CANDIDATES:
        if os.path.exists(c):
            return c
    found = shutil.which("msedge") or shutil.which("microsoft-edge")
    if not found:
        raise SystemExit("Microsoft Edge not found")
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="docs/example-report.html")
    ap.add_argument("--out", default="docs")
    ap.add_argument("--profile", required=True, help="throwaway Edge profile directory")
    args = ap.parse_args()
    edge = find_edge()
    report = Path(args.report).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name, view, theme, height in SHOTS:
        url = f"{report.as_uri()}?theme={theme}#{view}"
        target = out / name
        cmd = [edge, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-prefers-reduced-motion",
               f"--user-data-dir={args.profile}", "--no-first-run", f"--window-size=1280,{height}",
               "--virtual-time-budget=3000", f"--screenshot={target}", url]
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
        print(f"{name}: {target.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
