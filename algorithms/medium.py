#!/usr/bin/env python3
"""Run the existing Medium solver via its tested CLI (default: demo)."""
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    if any(a == "--instance" or a.startswith("--instance=") for a in sys.argv[1:]):
        raise SystemExit("This entry point is fixed to medium.")
    args = sys.argv[1:]
    if not any(a == "--mode" or a.startswith("--mode=") for a in args):
        args = ["--mode", "demo", *args]
    entry = Path(__file__).resolve().parent / "core" / "main.py"
    os.execv(sys.executable, [sys.executable, "-B", str(entry), "--instance", "medium", *args])
