"""Plot how the learners did and how much each choice cost."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = dict(
    bandit="#007D79",
    supervised="#6C4AC4",
    oracle="#24334B",
    sequential="#C65D17",
    **{"pilot-and-pick": "#B33B5E", "single": "#5B6777"},
)
LABELS = dict(
    bandit="Contextual bandit",
    supervised="Supervised ranker",
    oracle="Hindsight benchmark",
    sequential="Sequential fitted Q",
    **{"pilot-and-pick": "Pilot-and-pick", "single": "Training-best fixed arm"},
)


def figures(cfg, output):
    summary = json.loads((output / "summary.json").read_text())
    budget = max(cfg["budgets"])
    data = summary["main"][str(budget)]["methods"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#152638",
            "axes.titleweight": "bold",
            "figure.dpi": 125,
        }
    )
    fig, ax = plt.subplots(figsize=(8.0, 4.5), layout="constrained")
    for method in ("single", "supervised", "bandit", "pilot-and-pick", "sequential", "oracle"):
        mean, low, high = np.asarray(data[method]["curve"])
        steps = np.arange(len(mean)) * cfg["checkpoint"]
        ax.plot(
            steps,
            mean,
            label=LABELS[method],
            color=COLORS[method],
            lw=2,
            ls="--" if method == "oracle" else "-",
        )
        ax.fill_between(steps, low, high, color=COLORS[method], alpha=0.10, linewidth=0)
    ax.set(
        title="Performance on held-out configurations",
        xlabel="Total training transitions across all candidates",
        ylabel="Mean normalized greedy return",
    )
    ax.grid(axis="y", color="#DCE3EB", lw=0.7)
    ax.legend(frameon=False, ncol=2, loc="lower right", fontsize=8)
    fig.savefig(output / "learning_curves.png", dpi=220)
    plt.close(fig)
    with (output / "per_task.csv").open() as stream:
        rows = [
            r for r in csv.DictReader(stream) if r["study"] == "main" and int(r["budget"]) == budget
        ]
    fig, ax = plt.subplots(figsize=(8, 5.6), layout="constrained")
    keys = [r["task"] for r in rows if r["method"] == "bandit"]
    y = np.arange(len(keys))
    for method in ("bandit", "supervised", "sequential"):
        indexed = {r["task"]: float(r["regret"]) for r in rows if r["method"] == method}
        ax.scatter([indexed[k] for k in keys], y, color=COLORS[method], label=LABELS[method], s=24)
    ax.set_yticks(y, keys, fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0, color="#25344A", lw=0.7)
    for pos in (5.5, 11.5, 17.5):
        ax.axhline(pos, color="#DCE3EB", lw=0.7)
    ax.set(
        title=f"Regret by task at {budget:,} transitions", xlabel="Hindsight score minus selector score"
    )
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(output / "regret_by_task.png", dpi=220)
    plt.close(fig)
