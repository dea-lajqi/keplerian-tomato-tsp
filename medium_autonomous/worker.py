"""Isolate each worker and provide checkpoint-safe publication to legacy solvers."""
import ctypes
import os
from pathlib import Path
import runpy
import signal
import sys


def main():
    parent, module, *args = sys.argv[1:]
    # Under WSL/Linux, clean up workers if a supervisor disappears abruptly.
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "Could not set parent-death signal")
    if os.getppid() != int(parent):
        return
    from medium_autonomous.storage import atomic_json, retry
    import medium_coupled.checkpoint
    medium_coupled.checkpoint.atomic_json = atomic_json
    original = Path.read_text

    def resilient_read(path, *args, **kwargs):
        return retry(lambda: original(path, *args, **kwargs))

    Path.read_text = resilient_read
    sys.argv = [module, *args]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
