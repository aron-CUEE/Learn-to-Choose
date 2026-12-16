"""Score the choices on held-out tasks and compare them on the same seeds."""

from collections import Counter
import csv
import json
from random import Random
from time import perf_counter

import numpy as np

from .bench import ARMS, load_cache, normalize, seed
from .selection import METHODS, OBJECTIVES, context, execute, predict, trial
from .tasks import FAMILIES, anchors, tasks


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def curve(env, table, task, arm, study, role, rep):
    def run(a):
        return table[task.key, a, study["alphas"][a], role, rep]

    chosen_first = env.trace[0][0] if env.trace else arm
    local = [0] * len(ARMS)
    checked = [run(chosen_first)[0, 0]]
    for a, end, _ in env.trace:
        checked.extend(run(a)[local[a] + 1 : end + 1, 0])
        local[a] = end
    checked.extend(run(arm)[local[arm] + 1 : env.local[arm] + 1, 0])
    assert len(checked) == env.limit + 1 and sum(env.local) == env.limit
    seconds = sum(run(a)[end, 2] for a, end in enumerate(env.local) if end)
    # This counts the evaluator's reports along the allocated schedule.
    eval_steps = run(chosen_first)[0, 3]
    eval_steps += sum(np.sum(run(a)[1 : end + 1, 3]) for a, end in enumerate(env.local))
    return np.asarray(checked), seconds, int(eval_steps)


def score_study(name, study, cfg, table):
    runs = []
    checkpoint = cfg["checkpoint"]
    held_out = [t for t in tasks() if t.split == "test" and (name == "main" or t.family == name)]
    for task in held_out:
        for budget in cfg["budgets"]:
            at = budget // checkpoint
            ranking = np.array(
                [
                    np.mean(
                        [
                            normalize(
                                task, table[task.key, a, study["alphas"][a], "ranking", rep][at, 0]
                            )
                            for rep in range(cfg["ranking_seeds"])
                        ]
                    )
                    for a in range(len(ARMS))
                ]
            )
            oracle = int(np.argmax(ranking))
            for rep in range(cfg["scoring_seeds"]):
                rng = Random(seed(cfg["seed"], task.key, budget, rep, "scoring-choice"))
                outcomes = {}
                for method in METHODS:
                    env = trial(table, cfg, study["alphas"], (task, budget, rep), "scoring")
                    arm, reward, decision = execute(method, env, study, rng, forced=oracle)
                    raw, wall, evaluation_steps = curve(env, table, task, arm, study, "scoring", rep)
                    values = normalize(task, raw)
                    assert np.isclose(values[-1], reward[0])
                    hits = np.flatnonzero(values[1:] >= cfg["target"]) + 1
                    outcomes[method] = dict(
                        study=name,
                        family=task.family,
                        group=task.group,
                        task=task.key,
                        budget=budget,
                        seed=rep,
                        method=method,
                        algorithm=ARMS[arm],
                        raw_return=float(raw[-1]),
                        normalized=float(values[-1]),
                        hit=int(bool(len(hits))),
                        steps_to_target=int(hits[0] * checkpoint if len(hits) else budget),
                        training_seconds=float(wall),
                        decision_seconds=decision,
                        pilot_steps=len(env.trace) * cfg["pilot_block"],
                        final_arm_steps=env.local[arm] * checkpoint,
                        evaluation_steps=evaluation_steps,
                        top_pick=int(arm == oracle),
                        near_best=int(ranking[oracle] - ranking[arm] <= cfg["near_best"]),
                        path=";".join(f"{ARMS[a]}@{end*checkpoint}" for a, end, _ in env.trace),
                        curve=values.tolist(),
                    )
                for row in outcomes.values():
                    row["regret"] = outcomes["oracle"]["normalized"] - row["normalized"]
                    runs.append(row)
    return runs


def clustered_interval(values, cfg, label):
    """Average paired task means within groups, resampling groups within family."""
    by_family = {}
    for (family, group), group_values in values.items():
        by_family.setdefault(family, []).append(np.mean(group_values, axis=0))
    rng = np.random.default_rng(seed(cfg["seed"], label, "group-bootstrap"))
    means, boot = [], []
    for groups in by_family.values():
        array = np.asarray(groups)
        ids = rng.integers(len(array), size=(cfg["bootstrap_reps"], len(array)))
        means.append(array.mean(axis=0))
        boot.append(array[ids].mean(axis=1))
    low, high = np.quantile(np.mean(boot, axis=0), [0.025, 0.975], axis=0)
    return np.mean(means, axis=0), low, high


def group_metric(rows, metric):
    buckets = {}
    for row in rows:
        key = row["family"], row["group"]
        buckets.setdefault(key, []).append(row[metric])
    return buckets


def means_for(rows, cfg):
    means = {}
    for metric in ("normalized", "regret", "curve"):
        means[metric] = [
            np.asarray(x).tolist()
            for x in clustered_interval(group_metric(rows, metric), cfg, "shared")
        ]
    for metric in (
        "hit",
        "steps_to_target",
        "training_seconds",
        "decision_seconds",
        "pilot_steps",
        "top_pick",
        "near_best",
        "evaluation_steps",
    ):
        means[metric] = float(np.mean([r[metric] for r in rows]))
    per_task = {}
    for row in rows:
        per_task.setdefault(row["task"], []).append(row["normalized"])
    means["seed_sd"] = float(
        np.mean([np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in per_task.values()])
    )
    means["choices"] = dict(Counter(r["algorithm"] for r in rows))
    return means


def paired(rows, first, other, cfg):
    left = {(r["task"], r["seed"]): r for r in rows if r["method"] == first}
    comparisons = []
    for r in rows:
        if r["method"] == other:
            diff = left[r["task"], r["seed"]]["normalized"] - r["normalized"]
            comparisons.append(dict(r, difference=diff))
    return [
        float(x) for x in clustered_interval(group_metric(comparisons, "difference"), cfg, "shared")
    ]


def diagnostics(cfg, frozen, output):
    """Held-out-from-fit validation prediction errors for the CLI evidence display."""
    table = load_cache(output / "development.npz")
    model = frozen["studies"]["main"]
    error_data = {}
    for task in tasks():
        if task.split != "validation":
            continue
        for budget in cfg["budgets"]:
            x = context(task.profile(), budget)
            for arm, name in enumerate(ARMS):
                for rep in range(cfg["validation_seeds"]):
                    reward = trial(
                        table, cfg, model["alphas"], (task, budget, rep), "validation"
                    ).commit(arm)
                    for i, objective in enumerate(OBJECTIVES):
                        error = predict(model["models"]["bandit"]["weights"], x, i)[arm] - reward[i]
                        error_data.setdefault((budget, name, objective), []).append(error**2)
    results = {
        str(b): {a: {o: float(np.sqrt(np.mean(error_data[b, a, o]))) for o in OBJECTIVES} for a in ARMS}
        for b in cfg["budgets"]
    }
    (output / "diagnostics.json").write_text(json.dumps(results, indent=2) + "\n")


def candidate_scores(cfg, frozen, table):
    for name, study in frozen["studies"].items():
        for task in tasks():
            if task.split != "test" or (name != "main" and task.family != name):
                continue
            for arm, algorithm in enumerate(ARMS):
                for role in ("ranking", "scoring"):
                    runs = np.asarray(
                        [
                            table[task.key, arm, study["alphas"][arm], role, rep]
                            for rep in range(cfg[role + "_seeds"])
                        ]
                    )
                    for budget in cfg["budgets"]:
                        limit = budget // cfg["checkpoint"]
                        raw = runs[:, limit, 0]
                        yield dict(
                            study=name,
                            family=task.family,
                            task=task.key,
                            algorithm=algorithm,
                            role=role,
                            budget=budget,
                            raw_return=float(raw.mean()),
                            raw_seed_sd=float(raw.std(ddof=1)) if len(raw) > 1 else 0.0,
                            normalized=float(normalize(task, raw.mean())),
                            final_block_training_reward_per_step=float(runs[:, limit, 1].mean()),
                            training_seconds=float(runs[:, limit, 2].mean()),
                        )


def evaluate_all(cfg, output):
    start = perf_counter()
    frozen = json.loads((output / "frozen.json").read_text())
    if frozen["config"] != cfg:
        raise ValueError("Configuration differs from the frozen design")
    table = load_cache(output / "test.npz")
    rows = [
        r for name, study in frozen["studies"].items() for r in score_study(name, study, cfg, table)
    ]
    summary = {}
    per_task = []
    all_curves = []
    for name in frozen["studies"]:
        summary[name] = {}
        for budget in cfg["budgets"]:
            subset = [r for r in rows if r["study"] == name and r["budget"] == budget]
            methods = {m: means_for([r for r in subset if r["method"] == m], cfg) for m in METHODS}
            comparator = frozen["studies"][name]["validation_baseline"]
            contrasts = [
                ("bandit", comparator),
                ("bandit", "bandit-intercept"),
                ("sequential", "pilot-and-pick"),
                ("sequential", "bandit"),
                ("sequential", "sequential-blind"),
            ]
            summary[name][str(budget)] = dict(
                methods=methods,
                comparator=comparator,
                paired={f"{a} vs {b}": paired(subset, a, b, cfg) for a, b in contrasts},
            )
            for task in tasks():
                current = [r for r in subset if r["task"] == task.key]
                if not current:
                    continue
                low, high = anchors(task)
                for method in METHODS:
                    selected = [r for r in current if r["method"] == method]
                    per_task.append(
                        dict(
                            study=name,
                            budget=budget,
                            family=task.family,
                            task=task.key,
                            method=method,
                            random_anchor=low,
                            optimal_anchor=high,
                            raw_return=np.mean([r["raw_return"] for r in selected]),
                            raw_seed_sd=np.std([r["raw_return"] for r in selected], ddof=1),
                            normalized=np.mean([r["normalized"] for r in selected]),
                            regret=np.mean([r["regret"] for r in selected]),
                            choices=json.dumps(dict(Counter(r["algorithm"] for r in selected))),
                        )
                    )
    for r in rows:
        values = r.pop("curve")
        all_curves.append(
            values + [np.nan] * (max(cfg["budgets"]) // cfg["checkpoint"] + 1 - len(values))
        )
    write_csv(output / "run_scores.csv", rows)
    write_csv(output / "per_task.csv", per_task)
    write_csv(output / "candidate_scores.csv", list(candidate_scores(cfg, frozen, table)))
    np.savez_compressed(output / "curves.npz", values=np.asarray(all_curves, dtype=float))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    diagnostics(cfg, frozen, output)
    print(f"Scored {len(rows)} policy runs in {perf_counter()-start:.1f}s", flush=True)
