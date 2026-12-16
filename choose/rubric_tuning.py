"""See how much data it takes to make a reasonable choice."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from random import Random

import numpy as np

from .bench import ARMS, normalize, run_batch, seed
from .evaluation import write_csv
from .follow_up import ROOT, outer_tasks, write_json
from .follow_up_stats import bootstrap
from .follow_up_transport import TransportTask
from .selection import Ridge, context, predict
from .tasks import FAMILIES, dynamics, tasks

BUDGET = 8192
CHECKS = (128, 256, 512, 1024)
EPS = (0.15, 0.30, 0.60, 1.0)
PENALTIES = (0.03, 0.3, 1.0, 10.0)
FITS = 8
TEST_REPS = 10


def test_tasks():
    settings = (
        (6, 0.106, 0.94, 1.05),
        (10, 0.157, 1.06, 0.96),
        (12, 0.237, 0.98, 1.12),
        (8, 0.188, 1.03, 0.93),
    )
    return [
        TransportTask(f, 500 + i, v, *setting)
        for f in FAMILIES
        for i, setting in enumerate(settings)
        for v in range(2)
    ]


def data_for(cfg, ts, reps, role, workers):
    jobs = [
        (t, a, cfg["alpha_indices"][a], role, r, cfg) for t in ts for a in range(4) for r in range(reps)
    ]
    cache = run_batch(jobs, workers)
    return np.array(
        [
            [
                [
                    normalize(t, cache[t.key, a, cfg["alpha_indices"][a], role, r][-1][0])
                    for a in range(4)
                ]
                for r in range(reps)
            ]
            for t in ts
        ]
    )


def decisions(model, contexts):
    return (contexts @ np.asarray(model)[:, :, 0].T).argmax(axis=1)


def score(model, xs, values):
    picks = decisions(model, xs)
    return values[np.arange(len(xs)), :, picks]


def measure(model, contexts, values, eps):
    prediction = contexts @ model[:, :, 0].T
    residual = np.mean((prediction[:, None, :] - values) ** 2)
    val = score(model, contexts, values).mean()
    entropy = None
    if eps is not None:
        tied = prediction == prediction.max(axis=1, keepdims=True)
        p = eps / 4 + (1 - eps) * tied / tied.sum(axis=1, keepdims=True)
        entropy = float((-np.sum(p * np.log(p), axis=1)).mean() / np.log(4))
    return float(val), float(residual), entropy


def candidates(train, train_x, val, val_x):
    development = []
    models = []
    for fit in range(FITS):
        # Four scores per seed means a quarter as many seeds for the ranker.
        sub = train[:, fit * 32 : (fit + 1) * 32, :]
        fitted = {}
        for eps in (*EPS, None):
            rng = Random(seed(639718, fit, "logging"))
            estimator = Ridge(8, 1)
            label_count = 0
            cumulative_reward = 0.0
            snapshots = {}
            for round_idx in range(32 if eps is not None else 8):
                order = list(range(len(train_x)))
                rng.shuffle(order)
                for t in order:
                    x = train_x[t]
                    if eps is None:
                        chosen = range(4)
                    elif rng.random() < eps:
                        chosen = (rng.randrange(4),)
                    else:
                        predicted = predict(estimator.fit(1.0), x)
                        chosen = (rng.choice(np.flatnonzero(predicted == predicted.max()).tolist()),)
                    for a in chosen:
                        y = sub[t, round_idx, a]
                        estimator.update(a, x, [y])
                        cumulative_reward += y
                        label_count += 1
                    if label_count in CHECKS:
                        for penalty in PENALTIES:
                            model = estimator.fit(penalty)
                            val_score, loss, entropy = measure(model, val_x, val, eps)
                            key = label_count, eps, penalty
                            assert key not in snapshots
                            snapshots[key] = model
                            development.append(
                                dict(
                                    fit=fit,
                                    labels=label_count,
                                    epsilon=eps,
                                    ridge=penalty,
                                    validation_return=val_score,
                                    validation_mse=loss,
                                    logging_entropy=entropy,
                                    mean_acquired_reward=cumulative_reward / label_count,
                                )
                            )
            fitted.update(snapshots)
        models.append(fitted)
    return models, development


def run(output, workers):
    cfg = json.loads((ROOT / "configs/follow_up.json").read_text())
    cfg.update(seed=517632, budgets=[BUDGET])
    train_tasks = [t for t in tasks() if t.split == "train"]
    val_tasks = outer_tasks("outer_validation")
    fresh = test_tasks()
    train = data_for(cfg, train_tasks, 32 * FITS, "diagnostic_train", workers)
    val = data_for(cfg, val_tasks, 6, "diagnostic_validation", workers)
    xs = lambda ts: np.array([context(t.profile(), BUDGET) for t in ts])
    models, dev = candidates(train, xs(train_tasks), val, xs(val_tasks))
    choice = {}
    for name, opts in (("tuned bandit", EPS), ("balanced supervised", (None,))):
        means = {
            (e, p): np.mean(
                [
                    r["validation_return"]
                    for r in dev
                    if r["labels"] == 1024 and r["epsilon"] == e and r["ridge"] == p
                ]
            )
            for e in opts
            for p in PENALTIES
        }
        choice[name] = max(means, key=means.get)
    choice["frozen bandit"] = (0.30, 1.0)
    write_csv(output / "selector_validation.csv", dev)
    write_json(
        output / "selector_freeze.json",
        {
            "seed": cfg["seed"],
            "parameters": choice,
            "models": [
                {name: {str(n): fit[n, *key].tolist() for n in CHECKS} for name, key in choice.items()}
                for fit in models
            ],
        },
    )
    print("Selector validation freeze:", choice, flush=True)
    signature = lambda t: (t.horizon, dynamics(t))
    old = {signature(t) for t in train_tasks + val_tasks + outer_tasks("outer_test")}
    assert not old.intersection(signature(t) for t in fresh)
    held = data_for(cfg, fresh, TEST_REPS, "diagnostic_test", workers)
    results = []
    table = {}
    for name, key in choice.items():
        for n in CHECKS:
            for fit, mf in enumerate(models):
                pred = decisions(mf[n, *key], xs(fresh))
                table[name, n, fit] = pred
                for i, t in enumerate(fresh):
                    for rep in range(TEST_REPS):
                        a = pred[i]
                        results.append(
                            dict(
                                method=name,
                                labels=n,
                                fit=fit,
                                task=t.key,
                                family=t.family,
                                group=t.group,
                                variant=t.variant,
                                seed=rep,
                                arm=ARMS[a],
                                score=float(held[i, rep, a]),
                            )
                        )
    write_csv(output / "selector_test.csv", results)
    grouped = {}
    for name in choice:
        for n in CHECKS:
            case = [r for r in results if r["method"] == name and r["labels"] == n]
            actual = (
                np.array([score(models[i][n, *choice[name]], xs(fresh), held) for i in range(FITS)])
                .reshape(FITS, 4, 4, 2, TEST_REPS)
                .transpose(1, 2, 3, 0, 4)
            )
            other = (
                np.array(
                    [
                        score(models[i][n, *choice["balanced supervised"]], xs(fresh), held)
                        for i in range(FITS)
                    ]
                )
                .reshape(FITS, 4, 4, 2, TEST_REPS)
                .transpose(1, 2, 3, 0, 4)
            )
            delta = actual - other
            prev = CHECKS[CHECKS.index(n) - 1]
            switches = (
                np.mean([table[name, n, i] != table[name, prev, i] for i in range(FITS)])
                if n != CHECKS[0]
                else None
            )
            grouped.setdefault(name, {})[n] = dict(
                mean=float(actual.mean()),
                vs_supervised=float(delta.mean()),
                difference_interval=bootstrap(delta, 12000, 9136, True),
                choice_switch_from_previous=None if switches is None else float(switches),
                arm_counts=dict(Counter(r["arm"] for r in case)),
                by_family=dict(zip(FAMILIES, actual.mean(axis=(1, 2, 3, 4)).tolist())),
            )
    write_json(
        output / "selector_summary.json",
        dict(calibration=choice, test=grouped, monte_carlo=float(held[:, :, 3].mean())),
    )
    print("Selector audit scored", len(results), "fresh results.", flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "diagnostics/outputs")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    run(a.output, a.workers)


if __name__ == "__main__":
    main()
