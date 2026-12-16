"""Specific regressions for matched-budget and nested validation behavior."""

import unittest

import numpy as np

from choose.bench import ARMS
from choose.follow_up import METHODS, run_method, validate_partitions, validation_choice
from choose.follow_up_stats import bootstrap
from choose.follow_up_stream import outer_run


class ScriptedTrial:
    def __init__(self, gains):
        self.gains = [iter(v) for v in gains]
        self.probed = []

    def probe(self, arm):
        self.probed.append(arm)
        return next(self.gains[arm])

    def commit(self, arm):
        return np.array([arm])


class FollowUpTests(unittest.TestCase):
    def test_no_cross_split_dynamics_duplicates(self):
        validate_partitions()

    def test_halving_observes_only_the_surviving_two_arms_in_round_two(self):
        env = ScriptedTrial([[0.1], [0.8, 0.2], [0.2], [0.7, 0.9]])
        arm, score = run_method("halving", env, {}, {})
        self.assertEqual(env.probed, [0, 1, 2, 3, 1, 3])
        self.assertEqual(ARMS[arm], "Monte Carlo")
        self.assertEqual(score[0], 3)

    def test_validation_ties_use_declared_order(self):
        rows = [dict(meta_fit=0, method=m, normalized_return=1.0) for m in reversed(METHODS)]
        chosen, _ = validation_choice(rows, fits=1)
        self.assertEqual(chosen, [METHODS[0]])

    def test_online_controller_does_not_observe_unchosen_outcomes(self):
        rng = np.random.default_rng(117)
        full = rng.random((300, 4))
        for controller in ("stationary", "discounted"):
            score, actions = outer_run(controller, full, "single", 42)
            altered = rng.random(full.shape) * 100.0
            altered[np.arange(len(actions)), actions] = score
            checked_scores, checked_actions = outer_run(controller, altered, "single", 42)
            np.testing.assert_array_equal(checked_actions, actions)
            np.testing.assert_array_equal(checked_scores, score)

    def test_paired_bootstrap_preserves_a_constant_difference(self):
        values = np.full((4, 5, 2, 12, 8), 0.2)
        for include_rollouts in (False, True):
            np.testing.assert_allclose(bootstrap(values, 501, 44, include_rollouts), [0.2, 0.2])


if __name__ == "__main__":
    unittest.main()
