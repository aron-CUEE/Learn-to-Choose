"""Track what each learner sees, when it earns a reward and how its estimates change."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from math import log
from pathlib import Path

import numpy as np

from .bench import ARMS, normalize
from .evaluation import write_csv
from .follow_up import ROOT, outer_tasks, write_json
from .follow_up_exact import exact, kernel_matrices
from .follow_up_live_audit import LiveCandidate
from .rubric_tuning import test_tasks
from .tasks import advance, anchors, dynamics

BLOCK = 512
END = 32768
KEY_STEPS = (4096, 8192, 16384, 32768)


@lru_cache
def potential(task):
    model = dynamics(task)
    distance = np.full(task.states, task.horizon, dtype=float)
    for _ in range(task.horizon):
        previous = distance.copy()
        for s, actions in enumerate(model):
            options = [
                1 if reward > 0 else 1 + previous[dest]
                for row in actions
                for prob, dest, reward, done in row
                if prob and (reward > 0 or not done)
            ]
            distance[s] = min([previous[s], *options])
        if np.array_equal(distance, previous):
            break
    return -distance / task.horizon


@lru_cache
def entropy(epsilon, arms, tied):
    p = epsilon / arms
    q = p + (1 - epsilon) / tied
    return -(tied * q * log(q) + (arms - tied) * p * log(p)) / log(arms)


class Instrumented(LiveCandidate):
    def __init__(self, task, arm, cfg, rep, time_aware, shaped):
        self.time_aware = time_aware
        self.shaped = shaped
        self.errors = []
        self.entropies = []
        super().__init__(task, arm, cfg, rep, role="base_curves_fresh", evaluate_checkpoints=False)
        if time_aware:
            self.q = [[0.0] * task.actions for _ in range(task.states * task.horizon)]
        self.positive_count = 0
        self.first_positive = None

    def draw(self, state):
        row = self.q[state]
        self.entropies.append(entropy(self.exploration, len(row), row.count(max(row))))
        return super().draw(state)

    def update(self, dest, gain, terminal):
        if self.arm == 3:
            self.buffer.append((self.state, self.action, gain))
            if terminal:
                tail = 0.0
                for state, action, reward in reversed(self.buffer):
                    tail = reward + self.discount * tail
                    row = self.q[state]
                    error = tail - row[action]
                    self.errors.append(error * error)
                    row[action] += self.alpha * error
                self.buffer = []
            return None
        previous = self.q[self.state][self.action]
        next_action = super().update(dest, gain, terminal)
        error = (self.q[self.state][self.action] - previous) / self.alpha
        self.errors.append(error * error)
        return next_action

    def train(self, n):
        cumulative = 0.0
        task = self.task
        self.entropies.clear()
        self.errors.clear()
        for _ in range(n):
            physical = self.state % task.states
            dest, reward, done = advance(self.kernel, physical, self.action, self.transition_rng)
            self.episode_steps += 1
            done |= self.episode_steps == task.horizon
            if reward > 0:
                self.positive_count += 1
                if self.first_positive is None:
                    self.first_positive = self.steps + 1
            gain = reward
            if self.shaped:
                phi = potential(task)
                gain += self.discount * (0 if done else phi[dest]) - phi[physical]
            next_state = (
                dest + self.episode_steps * task.states if self.time_aware and not done else dest
            )
            next_action = self.update(next_state, gain, done)
            if done:
                self.episode_steps, self.state = 0, 0
                self.action = self.draw(0)
            else:
                self.state = next_state
                self.action = self.draw(next_state) if next_action is None else next_action
            self.steps += 1
            cumulative += reward
        return cumulative / n

    def policy_value(self):
        if not self.time_aware:
            return exact(self.task, self.q)
        task = self.task
        p, r = kernel_matrices(task)
        table = np.asarray(self.q).reshape(task.horizon, task.states, task.actions)
        winners = table == table.max(axis=2, keepdims=True)
        weights = winners / winners.sum(axis=2, keepdims=True)
        value = np.zeros(task.states)
        for pi in reversed(weights):
            value = (pi * (r + p @ value)).sum(axis=1)
        return float(value[0])


def one(job):
    task, arm, cfg, rep, mode = job
    learner = Instrumented(task, arm, cfg, rep, "time" in mode, "shape" in mode)
    low, hi = anchors(task)
    track = []
    for at in range(0, END + 1, BLOCK):
        behavior = learner.train(BLOCK) if at else None
        raw = learner.policy_value()
        assert np.isfinite(raw) and raw <= hi + 1e-8
        track.append(
            dict(
                task=task.key,
                family=task.family,
                arm=ARMS[arm],
                seed=rep,
                mode=mode,
                step=at,
                raw=raw,
                return_normalized=normalize(task, raw),
                behavior_reward=behavior,
                update_mse=(
                    None if not learner.errors else float(np.mean(learner.errors)) / (hi - low) ** 2
                ),
                behavior_entropy=None if not at else float(np.mean(learner.entropies)),
                first_positive=learner.first_positive,
                positive_count=learner.positive_count,
            )
        )
    return track


def report(rows):
    def means(sample):
        values = np.asarray([r["return_normalized"] for r in sample])
        return dict(
            mean=float(values.mean()),
            sd=float(values.std(ddof=1)),
            raw=float(np.mean([r["raw"] for r in sample])),
            any_positive=float(np.mean([r["positive_count"] > 0 for r in sample])),
        )

    grouped = {}
    for r in rows:
        if r["step"] in KEY_STEPS:
            key = (r["family"], r["arm"], r["mode"], r["step"])
            grouped.setdefault(key, []).append(r)
    return {"|".join(map(str, key)): means(values) for key, values in grouped.items()}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "diagnostics/outputs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--failure-cases", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "configs/follow_up.json").read_text())
    cfg.update(seed=375916, budgets=[END])
    suite = (
        [t for t in outer_tasks("outer_test") if t.key in ("lake-10-0", "chain-12-0")]
        if args.failure_cases
        else [t for t in test_tasks() if t.group in (500, 502)]
    )
    jobs = [
        (t, a, cfg, r, mode)
        for t in suite
        for a in range(4)
        for r in range(8)
        for mode in (("base", "time", "shape", "time+shape") if t.sparse else ("base",))
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        values = [item for chunk in pool.map(one, jobs, chunksize=2) for item in chunk]
    stem = "case" if args.failure_cases else "base"
    write_csv(args.output / (stem + "_curves.csv"), values)
    write_json(args.output / (stem + "_summary.json"), report(values))
    print(f"Instrumented {len(jobs)} runs and {len(values)} checkpoints", flush=True)


if __name__ == "__main__":
    main()
