"""Reload the dashboard's own modules after an update, so the live app doesn't need a reboot.

Streamlit re-reads app.py and the pages on every run, but modules they import can stay in memory from before
an update. A new page then asks an old module for something it doesn't have, and the app shows an ImportError.
"""

from __future__ import annotations

import importlib
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {"dashboard": ROOT / "dashboard", "housing_forecast": ROOT / "src" / "housing_forecast"}

_lock = threading.Lock()
_loaded: tuple | None = None  # the files as they were when the modules in memory were imported


def _files() -> tuple:
    found = []
    for folder in PACKAGES.values():
        for path in sorted(folder.rglob("*.py")):
            stat = path.stat()
            found.append((str(path), stat.st_mtime_ns, stat.st_size))
    return tuple(found)


def reload_if_changed() -> bool:
    """Forget the app's modules if their files changed, so the next import reads the new code.

    Call it before importing them. If an update is still being written, the next run sees another change
    and reloads again.
    """
    global _loaded
    with _lock:
        files = _files()
        changed = _loaded is not None and files != _loaded
        _loaded = files
        if changed:
            for name in list(sys.modules):
                # This module stays: it remembers what was loaded.
                if name.split(".")[0] in PACKAGES and name != __name__:
                    del sys.modules[name]
            importlib.invalidate_caches()
    return changed
