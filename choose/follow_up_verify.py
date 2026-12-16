"""Double-check the task splits, saved choices and scores."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from pathlib import Path
import json

import numpy as np

from .bench import ARMS, load_cache
from .follow_up import METHODS, outer_tasks, validate_partitions
from .tasks import dynamics


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def matrix_references(task):
    """Independently recompute references using a reward table and transition tensor."""
    s, a = task.states, task.actions
    rewards = np.zeros((s, a))
    continuation = np.zeros((s, a, s))
    for state, actions in enumerate(dynamics(task)):
        for arm, outcomes in enumerate(actions):
            assert np.isclose(sum(p for p, _, _, _ in outcomes), 1.0)
            for p, dest, reward, terminal in outcomes:
                rewards[state, arm] += p * reward
                if not terminal:
                    continuation[state, arm, dest] += p
    random, optimal = np.zeros(s), np.zeros(s)
    for _ in range(task.horizon):
        random = (rewards + continuation @ random).mean(axis=1)
        optimal = (rewards + continuation @ optimal).max(axis=1)
    return random[0], optimal[0]


def verify(path):
    validate_partitions()
    frozen = json.loads((path / "frozen_follow_up.json").read_text())
    summary = json.loads((path / "summary.json").read_text())
    cfg = frozen["config"]
    budget = cfg["budgets"][0]
    block = cfg["pilot_block"]
    validation = read_rows(path / "validation.csv")
    test = read_rows(path / "test.csv")
    means = defaultdict(list)
    validation_keys = set()
    for row in validation:
        means[row["meta_fit"], row["method"]].append(float(row["normalized_return"]))
        key = tuple(row[x] for x in ("meta_fit", "method", "task", "seed"))
        assert key not in validation_keys
        validation_keys.add(key)
    ids = sorted({int(fit) for fit, _ in means})
    chosen = []
    for fit in ids:
        scores = {
            method: sum(means[str(fit), method]) / len(means[str(fit), method]) for method in METHODS
        }
        assert np.allclose(
            list(scores.values()), list(frozen["validation_means"][fit].values()), atol=1e-12
        )
        # Somebody has to win a four-way tie. Keep the original order.
        chosen.append(max(METHODS, key=frozen["validation_means"][fit].get))
    assert chosen == frozen["choices"]
    assert dict(Counter(chosen)) == summary["validation_choice_counts"]
    count = len(outer_tasks("outer_validation")) * cfg["outer_validation_reps"]
    assert all(len(sample) == count for sample in means.values())
    assert set(row["task"] for row in validation) == {t.key for t in outer_tasks("outer_validation")}

    cache = load_cache(path / "outer_test.npz")
    tasks = {t.key: t for t in outer_tasks("outer_test")}
    assert set(tasks) == {row["task"] for row in test}
    assert not ({row["task"] for row in validation} & set(tasks))
    anchors = {key: matrix_references(task) for key, task in tasks.items()}
    methods = defaultdict(dict)
    for row in test:
        key = tuple(row[x] for x in ("meta_fit", "task", "seed"))
        method = row["method"]
        assert key not in methods[method]
        methods[method][key] = row
        probes = row["probes"].split(";") if row["probes"] else []
        pilot_cost = int(row["pilot_steps"])
        assert len(probes) * block == pilot_cost
        expected = budget - pilot_cost + probes.count(row["arm"]) * block
        final_steps = int(row["final_arm_steps"])
        assert final_steps == expected
        assert 0 < final_steps <= budget
        arm = ARMS.index(row["arm"])
        run = cache[row["task"], arm, cfg["alpha_indices"][arm], "outer_test", int(row["seed"])]
        raw = run[final_steps // cfg["checkpoint"], 0]
        assert raw == float(row["raw_return"])
        lower, upper = anchors[row["task"]]
        assert np.isclose(lower, float(row["random_anchor"])) and np.isclose(
            upper, float(row["optimal_anchor"])
        )
        normalized = (raw - lower) / (upper - lower)
        assert np.isclose(normalized, float(row["normalized_return"]), atol=1e-12)
        if method == "validation-selected":
            assert row["source"] == chosen[int(row["meta_fit"])]
        else:
            assert row["source"] == method
    assert set(methods) == set(METHODS) | {"validation-selected"}
    reference = methods["single"]
    assert len(reference) == len(tasks) * cfg["meta_fits"] * cfg["outer_test_reps"]
    for name, group in methods.items():
        assert group.keys() == reference.keys()
        actual = np.mean([float(r["normalized_return"]) for r in group.values()])
        delta = np.mean(
            [
                float(r["normalized_return"]) - float(reference[k]["normalized_return"])
                for k, r in group.items()
            ]
        )
        assert np.isclose(actual, summary["test"][name]["normalized"])
        assert np.isclose(delta, summary["test"][name]["delta_vs_monte_carlo"])
    for key, row in methods["validation-selected"].items():
        original = methods[row["source"]][key]
        assert all(value == original[col] for col, value in row.items() if col != "method")

    for model in frozen["models"]:
        samples = cfg["training_reps"] * 32
        assert model["models"]["bandit"]["labels"] == samples
        assert model["models"]["supervised"]["arm_counts"] == [samples // 4] * 4
        assert model["sequential_direct"]["labels"] + model["sequence"]["train_labels"] == samples
    print(
        f"Verified {len(validation):,} validation rows, {len(test):,} test rows, "
        f"{len(anchors)} independently recomputed normalization references, and all freezes."
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.output)


if __name__ == "__main__":
    main()
