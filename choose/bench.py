"""Train each candidate and check its progress along the way."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import blake2b
from pathlib import Path
from random import Random
from time import perf_counter
import json

import numpy as np

from .tasks import advance, anchors, dynamics, tasks

ARMS = ("Q-learning", "SARSA", "Expected SARSA", "Monte Carlo")


def seed(*parts):
    return int.from_bytes(blake2b(repr(parts).encode(), digest_size=8).digest(), "little")


def greedy(row, rng):
    peak = max(row)
    return rng.choice([index for index, value in enumerate(row) if value == peak])


def behavior(row, epsilon, rng):
    if rng.random() < epsilon:
        return rng.randrange(len(row))
    return greedy(row, rng)


def evaluate(task, q, rng, episodes):
    total = 0.0
    interactions = 0
    model = dynamics(task)
    winners = [tuple(a for a, v in enumerate(row) if v == max(row)) for row in q]
    for _ in range(episodes):
        state = 0
        for _ in range(task.horizon):
            state, reward, done = advance(model, state, rng.choice(winners[state]), rng)
            total += reward
            interactions += 1
            if done:
                break
    return total / episodes, interactions


def run_candidate(job):
    task, arm, alpha_index, role, replicate, cfg = job
    alpha = cfg["alpha_grid"][alpha_index]
    epsilon, gamma = cfg["epsilon"], cfg["gamma"]
    # Give the candidates the same starting seeds, even when the learning rate changes.
    key = (cfg["seed"], task.key, role, replicate)
    env_rng = Random(seed(*key, "environment"))
    policy_rng = Random(seed(*key, "behavior"))
    eval_rng = Random(seed(*key, "evaluation"))
    model = dynamics(task)
    q = [[0.0] * task.actions for _ in range(task.states)]
    path = []
    state, elapsed = 0, 0
    action = behavior(q[state], epsilon, policy_rng)
    block_sum, train_seconds = 0.0, 0.0
    rows = []
    raw, eval_count = evaluate(task, q, eval_rng, cfg["evaluation_episodes"])
    rows.append((raw, 0.0, 0.0, eval_count))
    start = perf_counter()
    for step in range(1, max(cfg["budgets"]) + 1):
        new, reward, terminal = advance(model, state, action, env_rng)
        elapsed += 1
        done = terminal or elapsed == task.horizon
        block_sum += reward
        if arm == 3:
            path.append((state, action, reward))
            if done:
                returns = 0.0
                for old, selected, gain in reversed(path):
                    returns = gain + gamma * returns
                    q[old][selected] += alpha * (returns - q[old][selected])
                path.clear()
        else:
            if done:
                continuation = 0.0
            elif arm == 1:
                next_action = behavior(q[new], epsilon, policy_rng)
                continuation = q[new][next_action]
            elif arm == 0:
                continuation = max(q[new])
            else:
                continuation = (1 - epsilon) * max(q[new]) + epsilon * sum(q[new]) / task.actions
            q[state][action] += alpha * (reward + gamma * continuation - q[state][action])
        if done:
            state, elapsed = 0, 0
            action = behavior(q[state], epsilon, policy_rng)
        else:
            state = new
            action = next_action if arm == 1 else behavior(q[state], epsilon, policy_rng)
        if step % cfg["checkpoint"] == 0:
            train_seconds += perf_counter() - start
            raw, eval_count = evaluate(task, q, eval_rng, cfg["evaluation_episodes"])
            rows.append((raw, block_sum / cfg["checkpoint"], train_seconds, eval_count))
            block_sum = 0.0
            start = perf_counter()
    return (task.key, arm, alpha_index, role, replicate), rows


def run_batch(jobs, workers):
    if workers == 1:
        return dict(map(run_candidate, jobs))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return dict(executor.map(run_candidate, jobs, chunksize=4))


def candidate_grid(cfg):
    return range(len(cfg["alpha_grid"]))


def write_cache(path, table):
    keys = list(table)
    np.savez_compressed(path, keys=np.asarray(keys), values=np.asarray([table[k] for k in keys]))


def load_cache(path):
    with np.load(path) as archive:
        return {
            (task, int(arm), int(alpha), role, int(rep)): values
            for (task, arm, alpha, role, rep), values in zip(archive["keys"], archive["values"])
        }


def normalize(task, value):
    low, high = anchors(task)
    return (value - low) / (high - low)


def fit_alphas(cfg, table, omitted=None):
    candidates = [t for t in tasks() if t.split == "validation" and t.family != omitted]
    chosen = []
    for arm in range(len(ARMS)):
        scores = [
            np.mean(
                [
                    normalize(
                        t, table[t.key, arm, alpha, "validation", rep][budget // cfg["checkpoint"], 0]
                    )
                    for t in candidates
                    for budget in cfg["budgets"]
                    for rep in range(cfg["validation_seeds"])
                ]
            )
            for alpha in candidate_grid(cfg)
        ]
        chosen.append(int(np.argmax(scores)))
    return chosen


def benchmark(cfg, output: Path, workers: int):
    start = perf_counter()
    development = [
        (t, arm, alpha, t.split, rep, cfg)
        for t in tasks()
        if t.split != "test"
        for arm in range(len(ARMS))
        for alpha in candidate_grid(cfg)
        for rep in range(cfg[t.split + "_seeds"])
    ]
    table = run_batch(development, workers)
    write_cache(output / "development.npz", table)
    print(f"Development: {len(table)} runs in {perf_counter()-start:.1f}s", flush=True)


def benchmark_test(cfg, output: Path, workers: int):
    start = perf_counter()
    frozen = json.loads((output / "frozen.json").read_text())
    if frozen["config"] != cfg:
        raise ValueError("Configuration differs from the frozen design")
    scoring = [
        (t, arm, alpha, role, rep, cfg)
        for t in tasks()
        if t.split == "test"
        for arm in range(len(ARMS))
        for alpha in sorted({item["alphas"][arm] for item in frozen["studies"].values()})
        for role in ("ranking", "scoring")
        for rep in range(cfg[role + "_seeds"])
    ]
    table = run_batch(scoring, workers)
    write_cache(output / "test.npz", table)
    print(f"Held-out benchmark: {len(table)} runs in {perf_counter()-start:.1f}s", flush=True)
