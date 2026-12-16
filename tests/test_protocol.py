import unittest

import numpy as np

from choose.bench import ARMS
from choose.selection import Feedback
from choose.tasks import anchors, dynamics, tasks


class ProtocolTests(unittest.TestCase):
    def test_group_splits_and_environment_references(self):
        group_splits = {}
        for task in tasks():
            group_splits.setdefault((task.family, task.group), set()).add(task.split)
            low, high = anchors(task)
            self.assertLess(low, high)
            for state in dynamics(task):
                for arm in state:
                    for _, new, _, done in arm:
                        if not done:
                            self.assertTrue(0 <= new < task.states)
                    self.assertAlmostEqual(sum(p for p, *_ in arm), 1.0)
        self.assertTrue(all(len(splits) == 1 for splits in group_splits.values()))

    def test_charged_resumption_and_chosen_arm_only(self):
        task = tasks()[0]
        config = {"checkpoint": 2, "pilot_block": 2, "target": 0.8, "time_penalty": 0.025}
        accesses = []

        class SpyTable:
            def __getitem__(self, key):
                accesses.append(key[1])
                return np.arange(20, dtype=float).reshape(5, 4)

        simulator = Feedback(task, 0, "train", config, [0] * len(ARMS), SpyTable(), 8)
        self.assertEqual(simulator.probe(1), 5.0)
        self.assertEqual(simulator.probe(1), 9.0)
        self.assertEqual(simulator.probe(2), 5.0)
        simulator.commit(1)
        self.assertEqual(simulator.local, [0, 3, 1, 0])
        self.assertEqual(simulator.paid, 4)
        self.assertEqual(accesses, [1, 1, 2, 1])
        with self.assertRaises(ValueError):
            simulator.commit(0)


if __name__ == "__main__":
    unittest.main()
