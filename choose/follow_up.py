"""Choose a selector on validation tasks before generating the test runs."""

from argparse import ArgumentParser
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter
import json

import numpy as np

from .bench import ARMS, load_cache, normalize, run_batch, seed, write_cache
from .evaluation import curve, write_csv
from .selection import Ridge, context, execute, fit_sequential, predict, trial
from .tasks import FAMILIES, Task, anchors, dynamics, tasks

ROOT = Path(__file__).resolve().parent.parent
METHODS = ("single", "pilot-and-pick", "halving", "bandit", "supervised", "sequential")
HELD_CONFIGURATIONS = (
    (6, 0.065),
    (10, 0.145),
    (7, 0.095),
    (11, 0.195),
    (8, 0.225),
    (9, 0.115),
    (6, 0.175),
)


@dataclass(frozen=True)
class OuterTask(Task):
    @property
    def size(self):
        return HELD_CONFIGURATIONS[self.group - 8][0] + self.variant

    @property
    def noise(self):
        return HELD_CONFIGURATIONS[self.group - 8][1] + 0.008 * self.variant

    @property
    def split(self):
        return "outer_validation" if self.group in (8, 9) else "outer_test"


def outer_tasks(role):
    return [
        OuterTask(family, group, variant)
        for family in FAMILIES
        for group in (range(8, 10) if role == "outer_validation" else range(10, 15))
        for variant in range(2)
    ]


def hash_inputs():
    files = (
        "follow_up/PROTOCOL.md",
        "choose/follow_up.py",
        "choose/selection.py",
        "choose/bench.py",
        "choose/tasks.py",
        "choose/evaluation.py",
        "choose/follow_up_stats.py",
    )
    return {path: sha256((ROOT / path).read_bytes()).hexdigest() for path in files}


def validate_partitions():
    """Check task identity and exact dynamics/horizon across partitions."""
    parts = [
        [t for t in tasks() if t.split == "train"],
        outer_tasks("outer_validation"),
        outer_tasks("outer_test"),
    ]
    used = set()
    for partition in parts:
        signatures = {(t.horizon, dynamics(t)) for t in partition}
        assert len(signatures) == len(partition)
        assert not used & signatures
        used.update(signatures)
        assert all(anchors(t)[1] > anchors(t)[0] for t in partition)
    old = {(t.horizon, dynamics(t)) for t in tasks()}
    assert all((t.horizon, dynamics(t)) not in old for partition in parts[1:] for t in partition)


def cache(cfg, output, workers, role):
    if role == "train":
        selected = [t for t in tasks() if t.split == "train"]
        count = cfg["meta_fits"] * cfg["training_reps"]
    else:
        selected = outer_tasks(role)
        count = cfg[role + "_reps"]
    jobs = [
        (t, a, cfg["alpha_indices"][a], role, r, cfg)
        for t in selected
        for a in range(len(ARMS))
        for r in range(count)
    ]
    data = {key: np.asarray(rows) for key, rows in run_batch(jobs, workers).items()}
    write_cache(output / (role + ".npz"), data)
    return data


def fit_ridge(cfg, data, samples, method):
    model = Ridge(8, 1)
    counts = Counter()
    rng = Random(seed(cfg["seed"], "follow-up-log", method))
    ordered = list(samples)
    rng.shuffle(ordered)
    for item in ordered:
        env = trial(data, cfg, cfg["alpha_indices"], item, "train")
        x = context(env.profile, env.budget)
        if method == "supervised":
            arms = range(len(ARMS))
        elif method == "direct" or rng.random() < cfg["bandit_epsilon"]:
            arms = [rng.randrange(len(ARMS))]
        else:
            prediction = predict(model.fit(1.0), x)
            arms = [rng.choice(np.flatnonzero(prediction == prediction.max()).tolist())]
        for arm in arms:
            interaction = trial(data, cfg, cfg["alpha_indices"], item, "train")
            outcome = interaction.commit(arm)[0]
            assert interaction.paid * cfg["checkpoint"] == item[1]
            model.update(arm, x, [outcome])
            counts[arm] += 1
    return {
        "weights": model.fit(1.0).tolist(),
        "labels": sum(counts.values()),
        "arm_counts": [counts[a] for a in range(len(ARMS))],
    }


def fit_models(cfg, data, repeat):
    budget = cfg["budgets"][0]
    train = [t for t in tasks() if t.split == "train"]
    reps = cfg["training_reps"]
    start = repeat * reps
    local = dict(cfg, seed=seed(cfg["seed"], repeat, "follow-up-fit"))

    def samples(indices):
        return [(t, budget, start + j) for t in train for j in indices]

    bandit = fit_ridge(local, data, samples(range(reps)), "bandit")
    supervised = fit_ridge(local, data, samples(range(reps // 4)), "supervised")
    direct = fit_ridge(local, data, samples(range(reps // 2)), "direct")
    sequence = fit_sequential(
        local, data, cfg["alpha_indices"], samples(range(reps // 2, reps)), [], direct, False
    )
    assert bandit["labels"] == supervised["labels"] == direct["labels"] + sequence["train_labels"]
    assert bandit["labels"] == len(train) * reps
    return {
        "single": ARMS.index("Monte Carlo"),
        "models": {"bandit": bandit, "supervised": supervised},
        "sequential_direct": direct,
        "sequence": sequence,
        "alphas": cfg["alpha_indices"],
    }


def run_method(method, env, model, cfg):
    if method == "halving":
        gains = [env.probe(a) for a in range(len(ARMS))]
        survivors = sorted(range(len(ARMS)), key=lambda a: (-gains[a], a))[:2]
        totals = {a: gains[a] + env.probe(a) for a in survivors}
        winner = min(survivors, key=lambda a: (-totals[a], a))
        return winner, env.commit(winner)
    if method == "sequential":
        model = dict(model, models={"bandit": model["sequential_direct"]})
    arm, scores, _ = execute(method, env, model, Random(cfg["seed"]))
    return arm, scores


def score(cfg, data, role, models):
    budget = cfg["budgets"][0]
    checkpoint = cfg["checkpoint"]
    for model_id, model in enumerate(models):
        for t in outer_tasks(role):
            for rep in range(cfg[role + "_reps"]):
                for method in METHODS:
                    env = trial(data, cfg, cfg["alpha_indices"], (t, budget, rep), role)
                    arm, values = run_method(method, env, model, cfg)
                    raw = data[t.key, arm, cfg["alpha_indices"][arm], role, rep][env.local[arm], 0]
                    assert np.isclose(values[0], normalize(t, raw))
                    assert sum(env.local) * checkpoint == budget
                    pilot_count = len(env.trace) * cfg["pilot_block"]
                    kept = sum(a == arm for a, _, _ in env.trace) * cfg["pilot_block"]
                    assert env.local[arm] * checkpoint == budget - pilot_count + kept
                    series, _, _ = curve(env, data, t, arm, model, role, rep)
                    hit = np.flatnonzero(normalize(t, series[1:]) >= cfg["target"])
                    yield dict(
                        role=role,
                        family=t.family,
                        group=t.group,
                        task=t.key,
                        variant=t.variant,
                        meta_fit=model_id,
                        seed=rep,
                        method=method,
                        arm=ARMS[arm],
                        raw_return=float(raw),
                        normalized_return=float(values[0]),
                        pilot_steps=pilot_count,
                        final_arm_steps=env.local[arm] * checkpoint,
                        hit=int(bool(len(hit))),
                        capped_steps=(int(hit[0]) + 1) * checkpoint if len(hit) else budget,
                        random_anchor=float(anchors(t)[0]),
                        optimal_anchor=float(anchors(t)[1]),
                        probes=";".join(ARMS[a] for a, _, _ in env.trace),
                    )


def validation_choice(rows, fits):
    by_fit = [{method: [] for method in METHODS} for _ in range(fits)]
    for row in rows:
        by_fit[row["meta_fit"]][row["method"]].append(row["normalized_return"])
    means = [{m: float(np.mean(values)) for m, values in subgroup.items()} for subgroup in by_fit]
    choices = [max(METHODS, key=scores.get) for scores in means]
    return choices, means


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def freeze(cfg, output, workers):
    if (output / "outer_test.npz").exists():
        raise ValueError("Use a new output directory for a new freeze")
    start = perf_counter()
    train = cache(cfg, output, workers, "train")
    models = [fit_models(cfg, train, repeat) for repeat in range(cfg["meta_fits"])]
    validation = cache(cfg, output, workers, "outer_validation")
    validation_rows = list(score(cfg, validation, "outer_validation", models))
    choices, means = validation_choice(validation_rows, len(models))
    frozen = dict(
        config=cfg,
        source_digests=hash_inputs(),
        models=models,
        choices=choices,
        validation_means=means,
        cache_rows={"train": len(train), "outer_validation": len(validation)},
    )
    write_json(output / "frozen_follow_up.json", frozen)
    write_csv(output / "validation.csv", validation_rows)
    print(
        f"Freeze completed in {perf_counter()-start:.1f}s. Validation choices: {dict(Counter(choices))}",
        flush=True,
    )


def test(cfg, output, workers):
    from .follow_up_stats import summarize

    start = perf_counter()
    frozen = json.loads((output / "frozen_follow_up.json").read_text())
    if frozen["config"] != cfg or frozen["source_digests"] != hash_inputs():
        raise ValueError("Protocol, implementation or configuration changed after freeze")
    held = cache(cfg, output, workers, "outer_test")
    rows = list(score(cfg, held, "outer_test", frozen["models"]))
    selected = [
        dict(row, method="validation-selected", source=row["method"])
        for row in rows
        if row["method"] == frozen["choices"][row["meta_fit"]]
    ]
    all_rows = [dict(row, source=row["method"]) for row in rows] + selected
    write_csv(output / "test.csv", all_rows)
    write_json(output / "summary.json", summarize(cfg, frozen, all_rows))
    print(f"Scored {len(all_rows)} rows in {perf_counter()-start:.1f}s", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/follow_up.json")
    parser.add_argument("--output", type=Path, default=ROOT / "follow_up/outputs")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("stage", choices=("freeze", "test", "full"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    assert cfg["training_reps"] % 4 == 0
    assert len(cfg["budgets"]) == len(cfg["ridge_grid"]) == 1
    assert cfg["sequential_passes"] == 1
    validate_partitions()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage != "test":
        freeze(cfg, args.output, args.workers)
    if args.stage != "freeze":
        test(cfg, args.output, args.workers)


if __name__ == "__main__":
    main()
