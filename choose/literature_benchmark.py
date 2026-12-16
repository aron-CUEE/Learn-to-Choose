"""Give LinUCB the same number of observations as the other selectors."""

from argparse import ArgumentParser
from pathlib import Path
from random import Random
import json

import numpy as np

from .bench import ARMS, seed
from .evaluation import write_csv
from .follow_up import ROOT, outer_tasks, write_json
from .follow_up_stats import bootstrap
from .follow_up_transport import TransportTask
from .rubric_tuning import BUDGET, CHECKS, FITS, PENALTIES, TEST_REPS, data_for, score, test_tasks
from .selection import Ridge, context
from .tasks import FAMILIES, dynamics, tasks

BONUSES = (0.0, 0.25, 1.0, 2.0)


def new_test():
    profiles = (
        (7, 0.129, 1.01, 1.03),
        (9, 0.088, 0.98, 0.96),
        (11, 0.201, 1.08, 1.12),
        (8, 0.253, 0.92, 0.94),
    )
    return [
        TransportTask(f, 740 + g, v, *profile)
        for f in FAMILIES
        for g, profile in enumerate(profiles)
        for v in range(2)
    ]


def linucb_fit(x, outcomes, bonus, fit):
    """Disjoint LinUCB logging from Li et al. (2010), with greedy evaluation."""
    estimator = Ridge(x.shape[1], 1)
    inverse = np.repeat(np.eye(x.shape[1])[None, :, :], len(ARMS), axis=0)
    rng = Random(seed(739124, fit, "linucb"))
    checkpoints = {}
    labels = 0
    for rep in range(outcomes.shape[1]):
        order = list(range(len(x)))
        rng.shuffle(order)
        for t in order:
            features = x[t]
            solved = inverse @ features
            prediction = np.sum(estimator.sum[:, :, 0] * solved, axis=1)
            width = np.sqrt(np.maximum(solved @ features, 0.0))
            index = prediction + bonus * width
            ties = np.flatnonzero(index == index.max()).tolist()
            action = rng.choice(ties)
            # Only look up the algorithm we picked.
            reward = outcomes[t, rep, action]
            estimator.update(action, features, [reward])
            update = solved[action]
            inverse[action] -= np.outer(update, update) / (1 + width[action] ** 2)
            labels += 1
            if labels in CHECKS:
                for penalty in PENALTIES:
                    checkpoints[labels, penalty] = estimator.fit(penalty)
    np.testing.assert_allclose(inverse, np.linalg.inv(estimator.gram + np.eye(x.shape[1])), atol=1e-12)
    return checkpoints


def interval(delta, groups):
    wrapped = delta.reshape(FITS, 4, groups, 2, TEST_REPS).transpose(1, 2, 3, 0, 4)
    return bootstrap(wrapped, 12000, 91724, True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "diagnostics/outputs")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "configs/follow_up.json").read_text())
    cfg.update(seed=517632, budgets=[BUDGET])
    archive = json.loads((ROOT / "diagnostics/outputs/selector_freeze.json").read_text())
    assert archive["seed"] == cfg["seed"]
    training = [t for t in tasks() if t.split == "train"]
    valid = outer_tasks("outer_validation")
    test = new_test()
    earlier = {
        (t.horizon, dynamics(t)) for t in tasks() + valid + outer_tasks("outer_test") + test_tasks()
    }
    current = {(t.horizon, dynamics(t)) for t in test}
    assert len(current) == len(test) and not current & earlier
    xtrain, xvalid, xtest = [
        np.array([context(t.profile(), BUDGET) for t in split]) for split in (training, valid, test)
    ]
    development = data_for(cfg, training, 32 * FITS, "diagnostic_train", args.workers)
    validation = data_for(cfg, valid, 6, "diagnostic_validation", args.workers)
    fits = [
        {
            bonus: linucb_fit(xtrain, development[:, i * 32 : (i + 1) * 32, :], bonus, i)
            for bonus in BONUSES
        }
        for i in range(FITS)
    ]
    trial_means = {
        (b, p): float(np.mean([score(model[b][1024, p], xvalid, validation).mean() for model in fits]))
        for b in BONUSES
        for p in PENALTIES
    }
    bonus, penalty = max(trial_means, key=trial_means.get)
    frozen = archive["models"]
    for i, model in enumerate(fits):
        frozen[i]["LinUCB"] = {str(n): model[bonus][n, penalty].tolist() for n in CHECKS}
    record = dict(
        selected=[bonus, penalty],
        valid_grid=[dict(bonus=b, ridge=p, mean=v) for (b, p), v in trial_means.items()],
        models=frozen,
        task_ids=[t.key for t in test],
    )
    write_json(args.output / "literature_freeze.json", record)
    print(f"Validation selected LinUCB bonus {bonus} and ridge {penalty}.", flush=True)
    outcomes = data_for(cfg, test, TEST_REPS, "literature_fresh_test", args.workers)
    methods = (*frozen[0], "fixed Monte Carlo")
    rows = []
    results = {}
    for n in CHECKS:
        cell = {}
        for name in methods:
            for fit, model in enumerate(frozen):
                if name == "fixed Monte Carlo":
                    values = outcomes[:, :, 3]
                    picks = np.full(len(test), 3)
                else:
                    weights = np.asarray(model[name][str(n)])
                    picks = (xtest @ weights[:, :, 0].T).argmax(axis=1)
                    values = score(weights, xtest, outcomes)
                cell.setdefault(name, []).append(values)
                for t, chosen, estimates in zip(test, picks, values):
                    for rep, val in enumerate(estimates):
                        rows.append(
                            dict(
                                method=name,
                                labels=n,
                                fit=fit,
                                task=t.key,
                                family=t.family,
                                group=t.group,
                                variant=t.variant,
                                seed=rep,
                                arm=ARMS[chosen],
                                score=float(val),
                            )
                        )
        reference = np.array(cell["tuned bandit"])
        lin = np.array(cell["LinUCB"])
        results[n] = {
            name: dict(
                mean=float(np.mean(v)),
                vs_tuned=float((np.asarray(v) - reference).mean()),
                vs_linucb=float((np.asarray(v) - lin).mean()),
                interval_vs_tuned=interval(np.asarray(v) - reference, 4),
                interval_vs_linucb=interval(np.asarray(v) - lin, 4),
            )
            for name, v in cell.items()
        }
    write_csv(args.output / "literature_test.csv", rows)
    write_json(
        args.output / "literature_summary.json",
        dict(settings=[bonus, penalty], test=results, means_validation=record["valid_grid"]),
    )
    print(f"Scored {len(rows):,} paired literature-comparison rows.", flush=True)


if __name__ == "__main__":
    main()
