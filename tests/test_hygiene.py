"""Repository hygiene: no em dash anywhere, stdlib-only runtime."""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml", ".html", ".txt", ".cfg", ".json", ".csv", ".gitignore"}
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", "build", "dist"}
EM_DASH = chr(0x2014)


def _text_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS) and not p.name.endswith(".egg-info"):
            if p.suffix in TEXT_SUFFIXES or p.name in {"LICENSE", ".gitignore"}:
                yield p


def test_no_em_dash_in_any_text_file():
    bad = [str(p.relative_to(ROOT)) for p in _text_files() if EM_DASH in p.read_text(encoding="utf-8", errors="ignore")]
    assert bad == []


def test_scan_covers_the_repo():
    names = {p.name for p in _text_files()}
    assert {"README.md", "pyproject.toml", "ci.yml", "cli.py", "LICENSE"} <= names


def test_runtime_imports_are_stdlib_only():
    stdlib = set(sys.stdlib_module_names)
    for p in (ROOT / "src" / "churn_lab").glob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mods = [node.module]
            else:
                continue
            for m in mods:
                assert m.split(".")[0] in stdlib | {"__future__"}, (p.name, m)
