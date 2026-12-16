"""Check what happens when the mix of tasks changes over time."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from .bench import seed
from .evaluation import write_csv
from .follow_up import ROOT, run_method, write_json
from .follow_up_novel import NewTrial, run as run_novel, tasks as new_tasks
from .follow_up_transport import benchmark_suite, make_suite
from .selection import trial

ARMS = ("single", "bandit", "supervised", "sequential")
POLICIES = ("fixed", "validated", "supervised", "uniform", "stationary", "discounted")
PHASE_LENGTH = 160
REPLAYS = 32


class OuterFeedback:
    def __init__(self, outcomes):
        self._outcomes = outcomes
        self.step = 0

    def choose(self, arm):
        reward = self._outcomes[self.step, arm]
        self.step += 1
        return reward


def outer_run(policy, rows, validated, run_seed):
    env = OuterFeedback(rows)
    rng = Random(run_seed)
    counts = np.zeros(len(ARMS))
    sums = np.zeros(len(ARMS))
    rewards, choices = [], []
    for step in range(len(rows)):
        if policy == "fixed":
            a = 0
        elif policy == "validated":
            a = ARMS.index(validated)
        elif policy == "supervised":
            a = ARMS.index("supervised")
        elif policy == "uniform":
            a = rng.randrange(len(ARMS))
        elif step < len(ARMS):
            a = step
        else:
            index = sums / counts + 0.25 * np.sqrt(np.log(max(2.0, counts.sum())) / counts)
            a = int(index.argmax())
        reward = env.choose(a)
        if policy == "discounted":
            counts *= 0.97
            sums *= 0.97
        counts[a] += 1
        sums[a] += np.clip(reward, 0.0, 1.0)
        rewards.append(float(reward))
        choices.append(a)
    assert env.step == len(rows)
    return np.asarray(rewards), np.asarray(choices)


def generate(cfg, frozen, output, workers):
    old = [t for t in make_suite("near") if t.family == "cliff"]
    new = new_tasks()
    trained_old = benchmark_suite(cfg, old, "stream", workers)
    jobs = [(t, a, r, cfg) for t in new for a in range(len(ARMS)) for r in range(16)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        trained_new = dict(pool.map(run_novel, jobs, chunksize=8))
    fits = frozen["models"]
    pools = [np.zeros((len(fits), len(suite), 16, len(ARMS))) for suite in (old, new)]
    for regime, suite in enumerate((old, new)):
        for ti, task in enumerate(suite):
            for fit, model in enumerate(fits):
                for rep in range(16):
                    for ai, method in enumerate(ARMS):
                        if regime:
                            env = NewTrial(task, trained_new, cfg, rep)
                        else:
                            env = trial(
                                trained_old,
                                cfg,
                                cfg["alpha_indices"],
                                (task, cfg["budgets"][0], rep),
                                "stream",
                            )
                        _, score = run_method(method, env, model, cfg)
                        pools[regime][fit, ti, rep, ai] = score[0]
    np.savez_compressed(output / "stream_pools.npz", cliff=pools[0], novel=pools[1])
    return pools


def analyze(cfg, frozen, pools, output):
    fits = len(frozen["models"])
    accum = np.zeros((len(POLICIES), fits, REPLAYS, 3))
    phase_results = Counter()
    phase_records = []
    reference_choices = []
    for fit in range(fits):
        selected = frozen["choices"][fit]
        assert selected in ARMS
        rank = [pooled[fit, :, :8].mean(axis=(0, 1)).argmax() for pooled in pools]
        reference_choices.append([ARMS[a] for a in rank])
        for rep in range(REPLAYS):
            rng = np.random.default_rng(seed(cfg["seed"], "physical-stream", fit, rep))
            parts, comparator = [], []
            for regime in (0, 1, 0):
                pool = pools[regime]
                indexes = rng.integers(pool.shape[1], size=PHASE_LENGTH)
                run_seeds = rng.integers(8, 16, size=PHASE_LENGTH)
                block = pool[fit, indexes, run_seeds, :]
                parts.append(block)
                comparator.append(block[:, rank[regime]])
            rows = np.concatenate(parts)
            for pi, method in enumerate(POLICIES):
                scores, decisions = outer_run(
                    method, rows, selected, seed(cfg["seed"], fit, rep, method)
                )
                for phase in range(3):
                    section = slice(phase * PHASE_LENGTH, (phase + 1) * PHASE_LENGTH)
                    value = scores[section]
                    accum[pi, fit, rep, phase] = value.mean()
                    for arm, count in enumerate(np.bincount(decisions[section], minlength=len(ARMS))):
                        phase_results[method, phase, ARMS[arm]] += int(count)
                    phase_records.append(
                        dict(
                            method=method,
                            fit=fit,
                            stream=rep,
                            phase=phase,
                            mean=float(value.mean()),
                            first_40=float(value[:40].mean()),
                            last_40=float(value[-40:].mean()),
                            reference_regret=float((comparator[phase] - value).mean()),
                        )
                    )
    write_csv(output / "stream_scores.csv", phase_records)
    result = {}
    rng = np.random.default_rng(951684)
    fit_choice = rng.integers(fits, size=(30000, fits))
    streams = rng.integers(REPLAYS, size=(30000, fits, REPLAYS))
    for pi, method in enumerate(POLICIES):
        by_phase = []
        diffs = accum[pi] - accum[0]
        for phase in range(3):
            select = [x for x in phase_records if x["method"] == method and x["phase"] == phase]
            by_phase.append(
                dict(
                    mean=float(accum[pi, :, :, phase].mean()),
                    first_40=float(np.mean([x["first_40"] for x in select])),
                    last_40=float(np.mean([x["last_40"] for x in select])),
                    reference_regret=float(np.mean([x["reference_regret"] for x in select])),
                    choices={a: phase_results[method, phase, a] for a in ARMS},
                )
            )
        boot = []
        for start in range(0, len(fit_choice), 300):
            end = start + 300
            picked = diffs[fit_choice[start:end, :, None], streams[start:end], :]
            boot.extend(picked.mean(axis=(1, 2, 3)))
        result[method] = dict(
            mean=float(accum[pi].mean()),
            difference=float(diffs.mean()),
            interval=np.quantile(boot, [0.025, 0.975]).tolist(),
            by_phase=by_phase,
        )
    return dict(
        projects_per_phase=PHASE_LENGTH,
        stream_replicates_per_fit=REPLAYS,
        reference_chosen=reference_choices,
        policies=result,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((ROOT / "follow_up/outputs/frozen_follow_up.json").read_text())
    cfg = dict(frozen["config"], seed=172039)
    start = perf_counter()
    pools = generate(cfg, frozen, args.output, args.workers)
    print(f"Built independent stream pools in {perf_counter()-start:.1f}s", flush=True)
    write_json(args.output / "stream_summary.json", analyze(cfg, frozen, pools, args.output))
    print(f"Completed online comparison in {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
