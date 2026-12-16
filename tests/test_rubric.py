"""Regression checks for diagnostics that could otherwise change the learner."""

import json
import unittest

import numpy as np

from choose.follow_up import ROOT
from choose.follow_up_live_audit import LiveCandidate
from choose.rubric_base import Instrumented, entropy
from choose.rubric_tuning import test_tasks as diagnostic_tasks
from choose.tasks import anchors


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / "configs/follow_up.json").read_text())
        self.task = diagnostic_tasks()[0]

    def test_unmodified_trajectory_is_identical_under_instrumentation(self):
        for arm in range(4):
            with self.subTest(arm=arm):
                actual = Instrumented(self.task, arm, self.cfg, 1, False, False)
                reference = LiveCandidate(
                    self.task, arm, self.cfg, 1, role="base_curves_fresh", evaluate_checkpoints=False
                )
                for _ in range(3):
                    self.assertEqual(actual.train(512), reference.train(512))
                    self.assertEqual(actual.q, reference.q)
                    self.assertEqual(actual.buffer, reference.buffer)

    def test_instrumented_time_aware_uniform_policy_matches_reference(self):
        model = Instrumented(self.task, 2, self.cfg, 2, True, False)
        self.assertAlmostEqual(model.policy_value(), anchors(self.task)[0], places=10)

    def test_uniform_ties_maximize_behavior_entropy(self):
        self.assertAlmostEqual(entropy(0.15, 4, 4), 1.0)
        self.assertTrue(np.isfinite(entropy(0.15, 4, 1)))
        self.assertLess(entropy(0.15, 4, 1), entropy(0.15, 4, 2))
