import errno
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from medium_autonomous.inputs import Tour, elite
from medium_autonomous.storage import atomic_json


class StorageTests(unittest.TestCase):
    def test_atomic_publish_retries_a_transient_lock(self):
        import os
        replace = os.replace
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            atomic_json(path, {"best": 175})
            calls = 0

            def locked_then_open(source, target):
                nonlocal calls
                calls += 1
                if calls < 3:
                    raise PermissionError(errno.EACCES, "sync locked")
                replace(source, target)

            with patch("medium_autonomous.storage.os.replace", locked_then_open):
                atomic_json(path, {"best": 174})
            self.assertEqual(calls, 3)
            self.assertEqual(json.loads(path.read_text()), {"best": 174})
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_atomic_failure_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            atomic_json(path, {"best": 175})
            with patch("medium_autonomous.storage.os.replace",
                       side_effect=OSError(errno.ENOSPC, "full")):
                with self.assertRaises(OSError):
                    atomic_json(path, {"best": 174})
            self.assertEqual(json.loads(path.read_text()), {"best": 175})

    def test_elite_keeps_fast_and_distinct_memberships(self):
        reference = Tour("base", "base", 174., 160., (1, 2), frozenset({(1, 2)}))
        fast = Tour("fast", "fast", 174.5, 164., (1, 2), frozenset({(1, 2)}))
        diverse = Tour("other", "other", 175., 155., (1, 3), frozenset({(1, 3)}))
        archive = {t.order: t for t in (reference, fast, diverse)}
        self.assertEqual(set(elite(archive, reference, 2)), {"fast", "other"})


if __name__ == "__main__":
    unittest.main()
