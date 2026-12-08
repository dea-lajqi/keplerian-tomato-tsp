#!/usr/bin/env python3
"""Compatibility entry point for historical scripts; real application: ../../main.py."""
import importlib.util
import os
from pathlib import Path
import sys

_entry = Path(__file__).resolve().parents[2] / "main.py"
if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, "-B", str(_entry), *sys.argv[1:]])
else:
    _spec = importlib.util.spec_from_file_location(__name__, _entry)
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[__name__] = _module
    _spec.loader.exec_module(_module)
