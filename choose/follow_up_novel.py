"""Try the trained selector on two new kinds of tasks."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from .bench import ARMS, seed, write_cache
from .follow_up import METHODS, ROOT, run_method, write_json
from .follow_up_live_audit import LiveCandidate
from .follow_up_stats import bootstrap

FAMILIES = ("river-current", "key-door")
GROUPS = 40
SEEDS = 24
METHOD_NAMES = METHODS + ("validation-selected",)


@dataclass(frozen=True)
class NewTask:
    family: str
    group: int
    variant: int
    length: int
    stochasticity: float
    horizon: int
    goal_value: float

    @property
    def key(self):
        return f"{self.family}-{self.group}-{self.variant}"

    @property
    def states(self):
        return self.length if self.family == FAMILIES[0] else 6 * self.length

    @property
    def actions(self):
        return 3 if self.family == FAMILIES[0] else 4

    def profile(self):
        return dict(
            observation="discrete",
            states=self.states,
            actions=self.actions,
            horizon=self.horizon,
            noise=self.stochasticity,
            sparse=int(self.family == FAMILIES[1]),
            risk=0.0,
        )


def tasks():
    mapping = []
    for family in FAMILIES:
        rng = Random(seed("novel-task-generator", 98713, family))
        for group in range(GROUPS):
            width = rng.randrange(5, 11)
            noise = rng.uniform(0.08, 0.27)
            payoff = rng.uniform(0.75, 1.35)
            multiplier = rng.randrange(5, 9)
            mapping.extend(
                NewTask(
                    family,
                    group,
                    v,
                    width + v,
                    round(noise + 0.005 * v, 6),
                    (width + v) * multiplier,
                    round(payoff, 6),
                )
                for v in range(2)
            )
    return mapping


def river_step(task, state, arm):
    left, right = max(0, state - 1), min(task.length - 1, state + 1)
    if arm == 0:
        return ((1.0, left, 0.015 if state == 0 else 0.0, False),)
    if arm == 2:
        return ((1.0, state, 0.0, False),)
    slip = task.stochasticity
    gain = task.goal_value if state == task.length - 1 else 0.0
    return ((0.55 - slip, right, gain, False), (slip, left, 0.0, False), (0.45, state, 0.0, False))


def grid_step(task, state, arm):
    n = task.length
    key, pos = divmod(state, 3 * n)
    row, col = divmod(pos, n)
    moves = ((0, 1), (-1, 0), (0, -1), (1, 0))
    dr, dc = moves[arm]
    rr = max(0, min(2, row + dr))
    cc = max(0, min(n - 1, col + dc))
    new_pos = rr * n + cc
    found = key or new_pos == 2 * n + (task.group % (n - 1))
    done = bool(found and new_pos == n - 1)
    return 3 * n * int(found) + new_pos, task.goal_value if done else 0.0, done


@lru_cache
def kernel(task):
    if task.family == FAMILIES[0]:
        return tuple(
            tuple(river_step(task, state, arm) for arm in range(task.actions))
            for state in range(task.states)
        )
    slip = task.stochasticity
    return tuple(
        tuple(
            (
                (1 - slip, *grid_step(task, s, a)),
                (slip / 2, *grid_step(task, s, (a + 1) % 4)),
                (slip / 2, *grid_step(task, s, (a - 1) % 4)),
            )
            for a in range(task.actions)
        )
        for s in range(task.states)
    )


@lru_cache
def references(task):
    a, s = task.actions, task.states
    trans = np.zeros((s, a, s))
    reward = np.zeros((s, a))
    for state, actions in enumerate(kernel(task)):
        for arm, outcomes in enumerate(actions):
            assert np.isclose(sum(p for p, *_ in outcomes), 1.0)
            for p, dest, r, done in outcomes:
                assert p >= 0 and 0 <= dest < s
                reward[state, arm] += p * r
                if not done:
                    trans[state, arm, dest] += p
    lo, hi = np.zeros(s), np.zeros(s)
    for _ in range(task.horizon):
        lo = (reward + trans @ lo).mean(axis=1)
        hi = (reward + trans @ hi).max(axis=1)
    assert hi[0] - lo[0] > 1e-5
    return lo[0], hi[0]


def run(job):
    task, arm, seed_id, cfg = job
    learner = LiveCandidate(task, arm, cfg, seed_id, role="novel", kernel=kernel(task))
    rows = [(learner.raw, 0.0)]
    block = cfg["checkpoint"]
    for _ in range(cfg["budgets"][0] // block):
        train = learner.train(block)
        rows.append((learner.raw, train))
    return (task.key, arm, cfg["alpha_indices"][arm], "novel", seed_id), np.asarray(rows)


class NewTrial:
    def __init__(self, task, table, cfg, run_seed):
        self.profile = task.profile()
        self.budget = cfg["budgets"][0]
        self.block = cfg["checkpoint"]
        self.local = [0] * len(ARMS)
        self.read = lambda arm: table[task.key, arm, cfg["alpha_indices"][arm], "novel", run_seed]
        self.finished = False
        self.anchors = references(task)

    def probe(self, arm):
        assert not self.finished
        self.local[arm] += 1
        assert self.block * sum(self.local) < self.budget
        return self.read(arm)[self.local[arm], 1]

    def commit(self, arm):
        assert not self.finished
        self.finished = True
        self.local[arm] += self.budget // self.block - sum(self.local)
        assert self.block * sum(self.local) == self.budget
        raw = self.read(arm)[self.local[arm], 0]
        low, high = self.anchors
        return np.array([(raw - low) / (high - low), raw])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    frozen = json.loads((ROOT / "follow_up/outputs/frozen_follow_up.json").read_text())
    cfg = dict(frozen["config"], seed=827102)
    suite = tasks()
    assert len({(t.horizon, kernel(t)) for t in suite}) == len(suite)
    references_by_task = {t.key: references(t) for t in suite}
    jobs = [(t, a, s, cfg) for t in suite for a in range(len(ARMS)) for s in range(SEEDS)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        table = dict(pool.map(run, jobs, chunksize=8))
    write_cache(args.output / "novel_candidates.npz", table)
    print(
        f"Benchmarked {len(table)} new-family candidate trajectories in {perf_counter()-start:.1f}s",
        flush=True,
    )
    fits = frozen["models"]
    shape = (len(METHOD_NAMES), 2, GROUPS, 2, len(fits), SEEDS)
    values, raw = np.full(shape, np.nan), np.full(shape, np.nan)
    for task in suite:
        family = FAMILIES.index(task.family)
        for fit, model in enumerate(fits):
            for s in range(SEEDS):
                for method_idx, method in enumerate(METHODS):
                    acquired = NewTrial(task, table, cfg, s)
                    _, outcomes = run_method(method, acquired, model, cfg)
                    values[method_idx, family, task.group, task.variant, fit, s] = outcomes[0]
                    raw[method_idx, family, task.group, task.variant, fit, s] = outcomes[1]
                    if method == frozen["choices"][fit]:
                        values[-1, family, task.group, task.variant, fit, s] = outcomes[0]
                        raw[-1, family, task.group, task.variant, fit, s] = outcomes[1]
    assert np.isfinite(values).all()
    np.savez_compressed(args.output / "novel_scores.npz", normalized=values, raw=raw)
    summary = {}
    for mi, method in enumerate(METHOD_NAMES):
        delta = values[mi] - values[0]
        summary[method] = dict(
            mean=float(values[mi].mean()),
            diff=float(delta.mean()),
            diff_by_family=dict(zip(FAMILIES, delta.mean(axis=(1, 2, 3, 4)).tolist())),
            raw_by_family=dict(zip(FAMILIES, raw[mi].mean(axis=(1, 2, 3, 4)).tolist())),
            interval=bootstrap(delta, 12000, cfg["seed"], False),
        )
    write_json(
        args.output / "novel_summary.json",
        dict(
            tasks=len(suite), evaluation_seeds=SEEDS, task_references=references_by_task, scores=summary
        ),
    )
    print(f"Scored {values.size} policy outcomes in {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
