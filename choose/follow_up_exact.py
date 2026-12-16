"""Work out the expected score from the transition probabilities."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .bench import ARMS
from .evaluation import write_csv
from .follow_up import METHODS, ROOT, outer_tasks, run_method, validation_choice, write_json
from .follow_up_live_audit import LiveCandidate, LiveTrial
from .follow_up_stats import bootstrap
from .follow_up_verify import read_rows
from .tasks import anchors, dynamics, FAMILIES


@lru_cache
def kernel_matrices(task):
    transition = np.zeros((task.states, task.actions, task.states))
    reward = np.zeros((task.states, task.actions))
    for state, actions in enumerate(dynamics(task)):
        for action, edges in enumerate(actions):
            for probability, dest, gain, terminal in edges:
                reward[state, action] += probability * gain
                if not terminal:
                    transition[state, action, dest] += probability
    return transition, reward


def exact(task, q):
    """Stationary greedy, uniformly tie-broken, finite-horizon policy value."""
    table = np.asarray(q)
    winners = table == table.max(axis=1, keepdims=True)
    policy = winners / winners.sum(axis=1, keepdims=True)
    p, r = kernel_matrices(task)
    flow = np.einsum("sa,sat->st", policy, p)
    gain = np.einsum("sa,sa->s", policy, r)
    value = np.zeros(task.states)
    for _ in range(task.horizon):
        value = gain + flow @ value
    return float(value[0])


class ExactTrial(LiveTrial):
    def __init__(self, task, cfg, rep, role):
        super().__init__(task, cfg, rep)
        self.role = role

    def candidate(self, arm):
        if arm not in self.candidates:
            self.candidates[arm] = LiveCandidate(
                self.task, arm, self.cfg, self.rep, role=self.role, evaluate_checkpoints=False
            )
        return self.candidates[arm]

    def commit(self, arm):
        assert not self.finished
        self.finished = True
        learner = self.candidate(arm)
        learner.train(self.budget - self.spent)
        self.spent = self.budget
        assert sum(c.steps for c in self.candidates.values()) == self.budget
        value = exact(self.task, learner.q)
        low, high = anchors(self.task)
        return np.array([(value - low) / (high - low), value, 0.0])


def simulate_group(args):
    task, cfg, model, expected = args
    result = []
    for row in expected:
        trial = ExactTrial(task, cfg, int(row["seed"]), row["role"])
        arm, score = run_method(row["method"], trial, model, cfg)
        assert ARMS[arm] == row["arm"] and trial.candidates[arm].steps == int(row["final_arm_steps"])
        result.append(
            {
                "role": row["role"],
                "family": row["family"],
                "group": int(row["group"]),
                "variant": int(row["variant"]),
                "task": row["task"],
                "seed": int(row["seed"]),
                "meta_fit": int(row["meta_fit"]),
                "method": row["method"],
                "arm": row["arm"],
                "normalized_return": float(score[0]),
                "exact_raw": float(score[1]),
                "checkpoint_mc_raw": float(row["raw_return"]),
            }
        )
    return result


def results(cfg, frozen, rows):
    values = np.full((len(METHODS) + 1, 4, 5, 2, cfg["meta_fits"], cfg["outer_test_reps"]), np.nan)
    chosen = frozen["choices"]
    for row in rows:
        method = row["method"]
        idx = (
            FAMILIES.index(row["family"]),
            row["group"] - 10,
            row["variant"],
            row["meta_fit"],
            row["seed"],
        )
        values[(METHODS.index(method),) + idx] = row["normalized_return"]
        if method == chosen[row["meta_fit"]]:
            values[(-1,) + idx] = row["normalized_return"]
    assert np.isfinite(values).all()
    table = {}
    for i, name in enumerate(METHODS + ("validation-selected",)):
        difference = values[i] - values[0]
        table[name] = dict(
            score=float(values[i].mean()),
            diff=float(difference.mean()),
            interval=bootstrap(difference, cfg["bootstrap_reps"], cfg["seed"] + 77, False),
        )
    return table


def independent_rollout_checks():
    """Check exact evaluation for the zero table against high-replication rollouts."""
    from random import Random
    from .bench import seed
    from .tasks import advance

    examples = [task for task in outer_tasks("outer_test") if task.variant == 0 and task.group == 10]
    for task in examples:
        estimate = exact(task, [[0.0] * task.actions for _ in range(task.states)])
        assert np.isclose(estimate, anchors(task)[0], atol=1e-9)
        rng = Random(seed("large-rollout-check", task.key))
        rewards = []
        env = dynamics(task)
        for _ in range(15000):
            state = 0
            total = 0.0
            for _ in range(task.horizon):
                state, reward, done = advance(env, state, rng.randrange(task.actions), rng)
                total += reward
                if done:
                    break
            rewards.append(total)
        error = abs(float(np.mean(rewards)) - estimate)
        sd = float(np.std(rewards, ddof=1)) / len(rewards) ** 0.5
        assert error <= 5 * sd + 1e-9, (task.key, estimate, error, sd)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "follow_up/outputs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    independent_rollout_checks()
    frozen = json.loads((args.input / "frozen_follow_up.json").read_text())
    cfg = frozen["config"]
    all_results = {}
    for role in ("outer_validation", "outer_test"):
        tasks = {task.key: task for task in outer_tasks(role)}
        split_file = "validation.csv" if role == "outer_validation" else "test.csv"
        buckets = {}
        for row in read_rows(args.input / split_file):
            if row["method"] != "validation-selected":
                buckets.setdefault((int(row["meta_fit"]), row["task"]), []).append(row)
        jobs = [
            (tasks[task], cfg, frozen["models"][fit], table) for (fit, task), table in buckets.items()
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [row for subset in pool.map(simulate_group, jobs) for row in subset]
        write_csv(args.output / (role + "_exact.csv"), rows)
        all_results[role] = len(rows)
        if role == "outer_validation":
            choices, _ = validation_choice(rows, cfg["meta_fits"])
            all_results["exact_validation_choice_counts"] = dict(Counter(choices))
            all_results["exact_validation_changed_fits"] = sum(
                x != y for x, y in zip(choices, frozen["choices"])
            )
        else:
            all_results["test_exact"] = results(cfg, frozen, rows)
        print(
            f"{role}: exact policy evaluation for {len(rows)} trajectories "
            f"in {perf_counter()-start:.1f}s",
            flush=True,
        )
    write_json(args.output / "exact_summary.json", all_results)


if __name__ == "__main__":
    main()
