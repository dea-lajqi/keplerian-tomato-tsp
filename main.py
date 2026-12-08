#!/usr/bin/env python3
"""Public entry point; the existing application lives in kttsp/."""
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    entry = Path(__file__).resolve().parent / "kttsp" / "main.py"
    os.execv(sys.executable, [sys.executable, "-B", str(entry), *sys.argv[1:]])
