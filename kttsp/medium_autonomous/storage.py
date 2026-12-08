"""Atomic JSON publication and retry for transient sync locks."""
import errno
import json
import os
from pathlib import Path
import tempfile
import time


def retry(operation, *, seconds=15.):
    deadline = time.monotonic() + seconds
    delay = .03
    while True:
        try:
            return operation()
        except OSError as error:
            transient = error.errno in (errno.EACCES, errno.EPERM, errno.EBUSY, errno.EAGAIN)
            transient |= getattr(error, "winerror", None) in (5, 32, 33)
            if not transient or time.monotonic() + delay > deadline:
                raise
            time.sleep(delay)
            delay = min(.8, 2 * delay)


def read_json(path):
    return retry(lambda: json.loads(Path(path).read_text(encoding="utf-8")))


def atomic_json(path, value):
    path = Path(path)
    retry(lambda: path.parent.mkdir(parents=True, exist_ok=True))
    fd, name = retry(lambda: tempfile.mkstemp(prefix=".publish-", suffix=".tmp", dir=path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, allow_nan=False, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        retry(lambda: os.replace(name, path))
        try:
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError:
            # Some mounted filesystems do not support directory fsync.
            pass
    finally:
        try:
            retry(lambda: Path(name).unlink(missing_ok=True), seconds=1.)
        except PermissionError:
            # An unused temporary may stay on a sync-locked mount.
            pass
