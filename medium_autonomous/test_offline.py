import errno
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from medium_autonomous.inputs import Tour, diverse_parents, elite, retain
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

    def test_keep_phase_variants_without_replacing_the_fastest(self):
        def tour(name, finish, clock, phase):
            return Tour("same", name, finish, 160., (1, 2), frozenset({(1, 2)}),
                        (clock,), (phase,), (), name)
        fastest = tour("fast", 174., 12., .98)
        noise = tour("noise", 174.1, 12.01, .02)
        orbit = tour("phase", 175., 12.08, .28)
        archive = {}
        self.assertTrue(retain(archive, fastest))
        self.assertFalse(retain(archive, noise))
        self.assertTrue(retain(archive, orbit))
        self.assertEqual(archive["same"], fastest)
        self.assertEqual(len(archive), 2)

    def test_phase_parent_uses_max_min_against_the_selected_parents(self):
        def tour(name, finish, edges):
            return Tour(name, name, finish, 160., (1,), frozenset(edges))
        base = tour("base", 170., {(0, 1), (1, 2), (2, 3)})
        fast = tour("fast", 171., {(3, 2), (2, 1), (1, 0)})
        clone = tour("clone", 172., {(3, 2), (2, 1), (0, 3)})
        diverse = tour("diverse", 173., {(0, 2), (2, 0), (3, 1)})
        outside = tour("outside", 190., {(0, 4), (4, 3), (3, 0)})
        archive = {t.order: t for t in (base, fast, clone, diverse, outside)}
        self.assertEqual(diverse_parents(archive, base, 2, 8.), ["fast", "diverse"])

    def test_phase_slots_can_select_a_pair_from_an_unselected_order(self):
        reference = Tour("base", "base", 170., 160., (1,), frozenset({(1, 2)}))
        parents = [Tour(str(i), str(i), 171.+.1*i, 160., (1,), frozenset({(2, i+3)}))
                   for i in range(7)]
        late = Tour("close", "close", 174., 160., (1,), reference.edges, (20.,), (.1,), (), "a")
        alternate = replace(late, path="later-phase", clocks=(20.3,), phases=(.3,), timing="b")
        archive = {t.order: t for t in (reference, *parents, late)}
        retain(archive, alternate)
        selected = diverse_parents(archive, reference, 8, 8.)
        self.assertEqual(len(selected), 8)
        self.assertIn("close", selected)
        self.assertIn("later-phase", selected)


if __name__ == "__main__":
    unittest.main()
