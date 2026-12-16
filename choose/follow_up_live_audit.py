"""Replay the same choices one step at a time with live learners."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from .bench import ARMS, seed
from .follow_up import ROOT, outer_tasks, run_method
from .follow_up_verify import read_rows
from .tasks import advance, anchors, dynamics


class LiveCandidate:
    """Step one actual learner and preserve its state when paused."""

    def __init__(
        self, task, arm, config, rep, *, role="outer_test", kernel=None, evaluate_checkpoints=True
    ):
        self.task, self.arm, self.cfg = task, arm, config
        key = (config["seed"], task.key, role, rep)
        self.transition_rng = Random(seed(*key, "environment"))
        self.behavior_rng = Random(seed(*key, "behavior"))
        self.evaluation_rng = Random(seed(*key, "evaluation"))
        self.kernel = dynamics(task) if kernel is None else kernel
        self.q = [[0.0] * task.actions for _ in range(task.states)]
        self.alpha = config["alpha_grid"][config["alpha_indices"][arm]]
        self.discount = config["gamma"]
        self.exploration = config["epsilon"]
        self.state = 0
        self.action = self.draw(0)
        self.episode_steps = 0
        self.buffer = []
        self.steps = 0
        self.evaluate_checkpoints = evaluate_checkpoints
        self.raw = self.evaluate() if evaluate_checkpoints else None

    @staticmethod
    def greedy_actions(row):
        maximum = max(row)
        return [action for action, value in enumerate(row) if value == maximum]

    def draw(self, state):
        if self.behavior_rng.random() < self.exploration:
            return self.behavior_rng.randrange(self.task.actions)
        return self.behavior_rng.choice(self.greedy_actions(self.q[state]))

    def evaluate(self):
        wins = [self.greedy_actions(row) for row in self.q]
        total = 0.0
        for _ in range(self.cfg["evaluation_episodes"]):
            state = 0
            for _ in range(self.task.horizon):
                move = self.evaluation_rng.choice(wins[state])
                state, reward, terminal = advance(self.kernel, state, move, self.evaluation_rng)
                total += reward
                if terminal:
                    break
        return total / self.cfg["evaluation_episodes"]

    def update(self, dest, gain, terminal):
        chosen_next = None
        if self.arm == 3:
            self.buffer.append((self.state, self.action, gain))
            if terminal:
                tail = 0.0
                for state, action, reward in reversed(self.buffer):
                    tail = reward + self.discount * tail
                    row = self.q[state]
                    row[action] += self.alpha * (tail - row[action])
                self.buffer = []
        else:
            continuation = 0.0
            if not terminal:
                next_row = self.q[dest]
                if self.arm == 1:
                    chosen_next = self.draw(dest)
                    continuation = next_row[chosen_next]
                elif self.arm == 2:
                    continuation = (1 - self.exploration) * max(next_row) + self.exploration * sum(
                        next_row
                    ) / self.task.actions
                else:
                    continuation = max(next_row)
            row = self.q[self.state]
            row[self.action] += self.alpha * (gain + self.discount * continuation - row[self.action])
        return chosen_next

    def train(self, n):
        cumulative = 0.0
        for _ in range(n):
            dest, gain, terminal = advance(self.kernel, self.state, self.action, self.transition_rng)
            self.episode_steps += 1
            terminal = terminal or self.episode_steps == self.task.horizon
            next_action = self.update(dest, gain, terminal)
            if terminal:
                self.episode_steps, self.state = 0, 0
                self.action = self.draw(self.state)
            else:
                self.state = dest
                self.action = self.draw(dest) if next_action is None else next_action
            self.steps += 1
            cumulative += gain
            if self.evaluate_checkpoints and self.steps % self.cfg["checkpoint"] == 0:
                self.raw = self.evaluate()
        return cumulative / n


class LiveTrial:
    def __init__(self, task, cfg, rep):
        self.task, self.cfg, self.rep = task, cfg, rep
        self.profile = task.profile()
        self.budget = cfg["budgets"][0]
        self.spent = 0
        self.pilots = 0
        self.finished = False
        self.candidates = {}

    def candidate(self, arm):
        if arm not in self.candidates:
            self.candidates[arm] = LiveCandidate(self.task, arm, self.cfg, self.rep)
        return self.candidates[arm]

    def probe(self, arm):
        block = self.cfg["pilot_block"]
        assert not self.finished and self.spent + block < self.budget
        gain = self.candidate(arm).train(block)
        self.spent += block
        self.pilots += block
        return gain

    def commit(self, arm):
        assert not self.finished
        self.finished = True
        candidate = self.candidate(arm)
        candidate.train(self.budget - self.spent)
        self.spent = self.budget
        assert sum(c.steps for c in self.candidates.values()) == self.budget
        low, high = anchors(self.task)
        return np.array([(candidate.raw - low) / (high - low), 0.0, 0.0])


def check(row, task, cfg, model):
    env = LiveTrial(task, cfg, int(row["seed"]))
    arm, score = run_method(row["source"], env, model, cfg)
    assert env.candidates[arm].raw == float(row["raw_return"])
    assert env.candidates[arm].steps == int(row["final_arm_steps"])
    assert env.pilots == int(row["pilot_steps"])
    assert ARMS[arm] == row["arm"]
    assert np.isclose(score[0], float(row["normalized_return"]), atol=1e-12)
    return 1


def check_bundle(job):
    rows, task, cfg, model = job
    return sum(check(r, task, cfg, model) for r in rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fits", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    start = perf_counter()
    frozen = json.loads((args.output / "frozen_follow_up.json").read_text())
    models = frozen["models"]
    assert 1 <= args.fits <= len(models)
    config = frozen["config"]
    task_by_key = {t.key: t for t in outer_tasks("outer_test")}
    groups = {}
    for row in read_rows(args.output / "test.csv"):
        fit = int(row["meta_fit"])
        if fit < args.fits and row["method"] != "validation-selected":
            groups.setdefault((fit, row["task"]), []).append(row)
    jobs = [(rows, task_by_key[key], config, models[fit]) for (fit, key), rows in groups.items()]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        n = sum(executor.map(check_bundle, jobs))
    print(
        f"Live replay verified {n:,} budgeted trajectories without any candidate cache "
        f"in {perf_counter()-start:.1f}s."
    )


if __name__ == "__main__":
    main()
