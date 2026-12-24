"""An update to a running app must not leave old modules behind the new pages."""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Runs in its own process: it replaces modules that other tests have imported.
UPDATE_WHILE_RUNNING = """
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest

charts, overview = Path("dashboard/charts.py"), Path("dashboard/views/overview.py")
new_charts, new_overview = charts.read_text("utf-8"), overview.read_text("utf-8")
# Before the update: no methods_figure, and a page that doesn't use it.
charts.write_text(new_charts.replace("def methods_figure(", "def not_there_yet("), "utf-8")
overview.write_text("import streamlit as st\\nimport dashboard.charts\\nst.title('Old page')", "utf-8")
at = AppTest.from_file("dashboard/app.py", default_timeout=60).run()
assert not at.exception and at.title[0].value == "Old page", at.exception
before = sys.modules["dashboard.charts"]

at.run()
assert sys.modules["dashboard.charts"] is before, "reloaded although nothing changed"

overview.write_text(new_overview, "utf-8")
charts.write_text(new_charts, "utf-8")
at.run()
assert not at.exception, at.exception[0].message
assert at.title[0].value == "US housing price outlook"
assert sys.modules["dashboard.charts"] is not before
"""


def test_running_app_picks_up_changed_modules(tmp_path):
    for folder in ("dashboard", "src", "configs", "published"):
        shutil.copytree(ROOT / folder, tmp_path / folder, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    shutil.copy(ROOT / "pyproject.toml", tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", UPDATE_WHILE_RUNNING], cwd=tmp_path, capture_output=True, text=True, timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
