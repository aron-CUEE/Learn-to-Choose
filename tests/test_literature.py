"""Check that the literature baseline only learns from requested outcomes."""

import unittest

import numpy as np

from choose.literature_benchmark import linucb_fit


class TracedOutcomes:
    def __init__(self, values):
        self.values = values
        self.shape = values.shape
        self.trace = []

    def __getitem__(self, index):
        self.trace.append(index)
        return self.values[index]


class LiteratureTests(unittest.TestCase):
    def test_unchosen_arms_cannot_change_the_fit(self):
        rng = np.random.default_rng(569)
        x = rng.normal(size=(32, 8))
        values = rng.random((32, 4, 4))
        first = TracedOutcomes(values)
        fitted = linucb_fit(x, first, bonus=0.25, fit=0)
        self.assertEqual(len(first.trace), 128)
        self.assertEqual(len({(t, s) for t, s, a in first.trace}), 128)
        altered = 1 - values
        for index in first.trace:
            altered[index] = values[index]
        second = TracedOutcomes(altered)
        refit = linucb_fit(x, second, bonus=0.25, fit=0)
        self.assertEqual(first.trace, second.trace)
        for name, model in fitted.items():
            np.testing.assert_array_equal(model, refit[name])
