"""Run the experiments or try a recommendation."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

from .bench import ARMS, benchmark, benchmark_test
from .evaluation import evaluate_all
from .figures import figures
from .selection import OBJECTIVES, context, predict, train
from .tasks import tasks


def demo(args):
    frozen = json.loads((args.output / "frozen.json").read_text())
    study = frozen["studies"]["main"]
    available = {t.key: t for t in tasks()}
    if args.list:
        for task in available.values():
            print(task.key, task.profile())
        return
    if not args.task and not args.profile:
        if not args.interactive:
            raise SystemExit("Select --task, --profile, --list, or --interactive")
        value = input("Task ID (try cliff-3-0), or paste a JSON profile: ").strip()
        if value.startswith("{"):
            args.profile = value
        else:
            args.task = value
        budget = input("Training transitions [8192]: ").strip()
        args.budget = int(budget or max(frozen["config"]["budgets"]))
        args.objective = input("Objective return, target, or time [return]: ").strip() or "return"
    if args.objective not in OBJECTIVES:
        raise SystemExit(f"Available objectives: {', '.join(OBJECTIVES)}")
    budget = args.budget if args.budget is not None else max(frozen["config"]["budgets"])
    if budget <= 0:
        raise SystemExit("The budget must be positive.")
    if args.profile:
        try:
            profile = json.loads(args.profile)
            if not isinstance(profile, dict):
                raise ValueError("The profile must be a JSON object.")
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    else:
        if args.task not in available:
            raise SystemExit("Unknown task ID. Run demo --list.")
        profile = available[args.task].profile()
    if profile.get("observation") != "discrete":
        raise SystemExit(
            "Outside benchmark coverage. This selector requires discrete integer state IDs."
        )
    fields = ("states", "actions", "horizon", "noise", "sparse", "risk")
    import math

    if not all(isinstance(profile.get(k), (int, float)) and math.isfinite(profile[k]) for k in fields):
        raise SystemExit("Supply finite numeric states, actions, horizon, noise, sparse, and risk.")
    if (
        any(profile[k] < 1 or profile[k] % 1 for k in fields[:3])
        or not 0 <= profile["noise"] <= 1
        or profile["sparse"] not in (0, 1)
        or profile["risk"] < 0
    ):
        raise SystemExit(
            "Use positive integer states/actions/horizon, noise in [0, 1], sparse 0 or 1, and nonnegative risk."
        )
    reference_budget = min(frozen["config"]["budgets"], key=lambda b: abs(b - budget))
    x = context(profile, budget)
    training = study["profiles"]
    distances = [(float(sum((x - context(p, budget)) ** 2) ** 0.5), p["task"]) for p in training]
    nearest = min(distances)
    outside = [
        k
        for k in fields
        if not min(p[k] for p in training) <= profile[k] <= max(p[k] for p in training)
    ]
    if not any(
        p["actions"] == profile["actions"] and p["sparse"] == profile["sparse"] for p in training
    ):
        outside.append("actions/sparsity combination")
    if budget not in frozen["config"]["budgets"]:
        outside.append("unmeasured budget")
    if nearest[0] > 0.25:
        outside.append("joint feature distance > 0.25")
    weights = study["models"]["bandit"]["weights"]
    predictions = predict(weights, x, OBJECTIVES.index(args.objective))
    order = sorted(range(len(ARMS)), key=lambda a: -predictions[a])
    rmse_path = args.output / "diagnostics.json"
    errors = json.loads(rmse_path.read_text())[str(reference_budget)] if rmse_path.exists() else {}
    print(
        f"Objective: {args.objective} | Budget: {budget:,} | Closest training profile: {nearest[1]} (distance {nearest[0]:.3f})"
    )
    print("Coverage:", ", ".join(outside) if outside else "inside implemented feature checks")
    if outside:
        print("Exploratory recommendation. Accuracy for this profile is unverified.")
    print(f"Recommendation: {ARMS[order[0]]}")
    print(f"Predicted lead over second choice: {predictions[order[0]]-predictions[order[1]]:.3f}")
    counts = study["models"]["bandit"]["labels_per_arm"]
    for arm in order:
        name = ARMS[arm]
        error = f" | validation RMSE {errors[name][args.objective]:.3f}" if errors else ""
        print(f"  {name:15s} {predictions[arm]: .3f} | {counts[arm]} logged training outcomes{error}")
    if errors:
        print(
            f"RMSE is historical prediction error at {reference_budget:,} steps. It is not a confidence interval."
        )
    print("Eligible alternatives are the remaining tabular algorithms above.")
    print(
        "Estimated winners by objective:",
        ", ".join(
            f"{o}={ARMS[int(predict(weights, x, i).argmax())]}" for i, o in enumerate(OBJECTIVES)
        ),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/full.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--workers", type=int, default=1)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("benchmark", "train", "benchmark-test", "evaluate", "figures", "full"):
        sub.add_parser(stage)
    demo_parser = sub.add_parser("demo")
    mode = demo_parser.add_mutually_exclusive_group()
    mode.add_argument("--task")
    mode.add_argument("--profile")
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--interactive", action="store_true")
    demo_parser.add_argument("--budget", type=int)
    demo_parser.add_argument("--objective", choices=OBJECTIVES, default="return")
    args = parser.parse_args()
    if args.stage == "demo":
        demo(args)
        return
    cfg = json.loads(args.config.read_text())
    block, checkpoint = cfg["pilot_block"], cfg["checkpoint"]
    if (
        checkpoint <= 0
        or block <= 0
        or block % checkpoint
        or any(b % checkpoint or b <= 4 * block for b in cfg["budgets"])
    ):
        parser.error(
            "Pilot block and budgets must be checkpoint multiples, with budget > four pilot blocks."
        )
    if args.workers < 1:
        parser.error("Use at least one worker.")
    args.output.mkdir(parents=True, exist_ok=True)
    stages = {
        "benchmark": lambda: benchmark(cfg, args.output, args.workers),
        "train": lambda: train(cfg, args.output),
        "benchmark-test": lambda: benchmark_test(cfg, args.output, args.workers),
        "evaluate": lambda: evaluate_all(cfg, args.output),
        "figures": lambda: figures(cfg, args.output),
    }
    if args.stage == "full":
        start = perf_counter()
        for action in stages.values():
            action()
        print(f"End-to-end elapsed: {perf_counter()-start:.1f}s")
    else:
        stages[args.stage]()


if __name__ == "__main__":
    main()
