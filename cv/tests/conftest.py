"""Shared pytest setup for the CV module.

Scripts in cv/scripts are standalone CLIs; tests import their pure functions
by putting that directory on sys.path. All fixtures in these tests are
SYNTHETIC (generated in tmp dirs) and contain no real dataset content.
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
