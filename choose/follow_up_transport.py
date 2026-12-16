"""Try new task settings with the selectors we already trained."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from random import Random
from time import perf_counter
import json

import numpy as np

from .bench import ARMS, normalize, run_batch, seed, write_cache
from .follow_up import METHODS, ROOT, outer_tasks, run_method, write_json
from .follow_up_stats import bootstrap
from .selection import trial
from .tasks import FAMILIES, Task, anchors, dynamics, tasks

GROUPS = 48
REPLICATES = 16
METHOD_NAMES = METHODS + ("validation-selected",)


@dataclass(frozen=True)
class TransportTask(Task):
    width: int
    slip: float
    duration_multiplier: float
    hazard_multiplier: float

    @property
    def size(self):
        return self.width + self.variant

    @property
    def noise(self):
        return self.slip + 0.004 * self.variant

    @property
    def horizon(self):
        return round(super().horizon * self.duration_multiplier)

    @property
    def risk(self):
        return super().risk * self.hazard_multiplier


def make_suite(name):
    rng = Random(seed(340167, "task-generator", name))
    challenge = name == "stress"
    first = 100 if challenge else 20
    suite = []
    for family in FAMILIES:
        for group in range(first, first + GROUPS):
            width = rng.randrange(10, 16) if challenge else rng.randrange(5, 12)
            slip = rng.uniform(0.24, 0.38) if challenge else rng.uniform(0.035, 0.215)
            duration = rng.uniform(0.65, 1.40) if challenge else rng.uniform(0.90, 1.10)
            hazard = rng.uniform(0.75, 1.40) if challenge else rng.uniform(0.90, 1.10)
            suite.extend(
                TransportTask(
                    family, group, variant, width, round(slip, 6), round(duration, 6), round(hazard, 6)
                )
                for variant in range(2)
            )
    return suite


def benchmark_suite(cfg, suite, role, workers):
    jobs = [
        (t, arm, cfg["alpha_indices"][arm], role, rep, cfg)
        for t in suite
        for arm in range(len(ARMS))
        for rep in range(REPLICATES)
    ]
    return {key: np.asarray(rows) for key, rows in run_batch(jobs, workers).items()}


def validate_suite(tables):
    reference = {
        (t.horizon, dynamics(t))
        for t in tasks() + outer_tasks("outer_validation") + outer_tasks("outer_test")
    }
    for table in tables:
        signatures = {(t.horizon, dynamics(t)) for t in table}
        assert len(signatures) == len(table)
        assert not reference & signatures
        reference |= signatures
        for t in table:
            assert anchors(t)[1] > anchors(t)[0]


def score_suite(cfg, frozen, suite, table, role):
    fits = frozen["models"]
    budget = cfg["budgets"][0]
    base_group = suite[0].group
    values = np.zeros((len(METHOD_NAMES), 4, GROUPS, 2, len(fits), REPLICATES))
    chosen_arms = {method: Counter() for method in METHOD_NAMES}
    for task in suite:
        fi = FAMILIES.index(task.family)
        for run_seed in range(REPLICATES):
            for fit, model in enumerate(fits):
                for mi, method in enumerate(METHODS):
                    env = trial(table, cfg, cfg["alpha_indices"], (task, budget, run_seed), role)
                    choice, reward = run_method(method, env, model, cfg)
                    assert sum(env.local) * cfg["checkpoint"] == budget
                    obs = table[task.key, choice, cfg["alpha_indices"][choice], role, run_seed][
                        env.local[choice], 0
                    ]
                    assert np.isclose(reward[0], normalize(task, obs), atol=1e-12)
                    values[mi, fi, task.group - base_group, task.variant, fit, run_seed] = reward[0]
                    chosen_arms[method][ARMS[choice]] += 1
                    if method == frozen["choices"][fit]:
                        values[-1, fi, task.group - base_group, task.variant, fit, run_seed] = reward[0]
                        chosen_arms["validation-selected"][ARMS[choice]] += 1
    assert sum(chosen_arms["validation-selected"].values()) == len(suite) * REPLICATES * len(fits)
    results = {}
    for mi, method in enumerate(METHOD_NAMES):
        delta = values[mi] - values[0]
        results[method] = dict(
            score=float(values[mi].mean()),
            diff=float(delta.mean()),
            by_family=dict(zip(FAMILIES, delta.mean(axis=(1, 2, 3, 4)).tolist())),
            interval=bootstrap(delta, 12000, cfg["seed"], False),
            arm_counts=dict(chosen_arms[method]),
        )
    return results, values


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, default=ROOT / "follow_up/outputs/frozen_follow_up.json")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    start = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(args.frozen.read_text())
    cfg = dict(frozen["config"], seed=528481)
    names = ("near", "stress")
    tables = [make_suite(name) for name in names]
    validate_suite(tables)
    result = {}
    for name, suite in zip(names, tables):
        role = "transport_" + name
        table = benchmark_suite(cfg, suite, role, args.workers)
        print(
            f"{name}: benchmarked {len(table)} candidate trajectories in {perf_counter()-start:.1f}s",
            flush=True,
        )
        results, values = score_suite(cfg, frozen, suite, table, role)
        write_cache(args.output / (role + "_candidates.npz"), table)
        np.savez_compressed(args.output / (role + "_scores.npz"), scores=values)
        result[name] = dict(tasks=len(suite), score_seeds=REPLICATES, methods=results)
        write_json(args.output / "transport_summary.json", result)
        print(
            f"{name}: validated {values.size} policy scores in {perf_counter()-start:.1f}s", flush=True
        )


if __name__ == "__main__":
    main()
