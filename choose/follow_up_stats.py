"""Resample paired results together so each method faces the same tasks."""

from collections import Counter

import numpy as np

from .tasks import FAMILIES


def bootstrap(delta, repetitions, random_seed, include_rollouts):
    """delta axes are family, group, variant, meta-fit, held-out scoring replicate."""
    families, groups, variants, fits, seeds = delta.shape
    rng = np.random.default_rng(random_seed)
    sampled = []
    for start in range(0, repetitions, 400):
        size = min(400, repetitions - start)
        meta = rng.integers(fits, size=(size, fits))
        result = np.zeros(size)
        for family in range(families):
            task_ids = rng.integers(groups, size=(size, groups))
            if not include_rollouts:
                values = delta[family].mean(axis=-1)
                picked = values[
                    task_ids[:, :, None, None],
                    np.arange(variants)[None, None, :, None],
                    meta[:, None, None, :],
                ]
            else:
                rollouts = rng.integers(seeds, size=(size, groups, variants, seeds))
                picked = delta[
                    family,
                    task_ids[:, :, None, None, None],
                    np.arange(variants)[None, None, :, None, None],
                    meta[:, None, None, :, None],
                    rollouts[:, :, :, None, :],
                ]
            result += picked.mean(axis=tuple(range(1, picked.ndim))) / families
        sampled.extend(result)
    return np.quantile(sampled, [0.025, 0.975]).tolist()


def summarize(cfg, frozen, rows):
    indexed = {}
    by_method = {}
    for r in rows:
        method = r["method"]
        key = method, r["family"], r["group"], r["variant"], r["meta_fit"], r["seed"]
        assert key not in indexed
        indexed[key] = r["normalized_return"]
        by_method.setdefault(method, []).append(r)
    results = {}
    fixed = "single"
    for method, method_rows in by_method.items():
        delta = np.array(
            [
                [
                    [
                        [
                            [
                                indexed[method, f, g, v, m, s] - indexed[fixed, f, g, v, m, s]
                                for s in range(cfg["outer_test_reps"])
                            ]
                            for m in range(cfg["meta_fits"])
                        ]
                        for v in range(2)
                    ]
                    for g in range(10, 15)
                ]
                for f in FAMILIES
            ]
        )
        results[method] = dict(
            normalized=float(np.mean([r["normalized_return"] for r in method_rows])),
            delta_vs_monte_carlo=float(delta.mean()),
            group_and_fit_interval=bootstrap(delta, cfg["bootstrap_reps"], cfg["seed"], False),
            group_fit_and_rollout_interval=bootstrap(
                delta, cfg["bootstrap_reps"], cfg["seed"] + 1, True
            ),
            delta_by_family=dict(zip(FAMILIES, delta.mean(axis=(1, 2, 3, 4)).tolist())),
            pilot_steps=float(np.mean([r["pilot_steps"] for r in method_rows])),
            hit_rate=float(np.mean([r["hit"] for r in method_rows])),
            capped_steps=float(np.mean([r["capped_steps"] for r in method_rows])),
            arm_counts=dict(Counter(r["arm"] for r in method_rows)),
        )
    return dict(
        test=results,
        validation_choice_counts=dict(Counter(frozen["choices"])),
        mean_validation_selected=float(
            np.mean(
                [means[chosen] for chosen, means in zip(frozen["choices"], frozen["validation_means"])]
            )
        ),
        meta_fits=cfg["meta_fits"],
        rows=len(rows),
    )
