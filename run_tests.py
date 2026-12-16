"""Run a quick check, reproduce the results or try the demo."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp, TemporaryDirectory
from zipfile import ZipFile
import shutil

ROOT = Path(__file__).resolve().parent


def prepare(destination):
    """Restore archived inputs and overlay the editable source for this run."""
    with ZipFile(ROOT / "evidence.zip") as archive:
        archive.extractall(destination)
    for folder in ("choose", "tests", "configs"):
        shutil.copytree(
            ROOT / folder,
            destination / folder,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )


def run(workspace, module, *args):
    command = [sys.executable, "-m", module, *map(str, args)]
    print("Running", " ".join(command), flush=True)
    subprocess.run(command, cwd=workspace, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite",
        nargs="?",
        default="quick",
        choices=[
            "quick",
            "unit",
            "audit",
            "smoke",
            "core",
            "allocation",
            "failures",
            "literature",
            "all",
            "demo",
            "expand",
        ],
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Enable Python assertions for the scoring checks.")
    os.environ.update(OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONUTF8="1")
    suites = {
        "quick": ["unit", "audit", "smoke"],
        "all": ["unit", "audit", "smoke", "core", "allocation", "failures", "literature"],
    }
    if args.suite == "expand":
        destination = ROOT / "expanded"
        destination.mkdir(exist_ok=False)
        prepare(destination)
        print("Research files extracted to", destination)
        return
    with TemporaryDirectory(prefix="rl-") as temporary:
        workspace = Path(temporary)
        prepare(workspace)
        if args.suite == "demo":
            run(workspace, "choose", "demo", "--interactive")
            return
        execute(workspace, args, suites)


def execute(workspace, args, suites):
    for suite in suites.get(args.suite, [args.suite]):
        if suite == "unit":
            run(workspace, "unittest", "discover", "-s", "tests", "-v")
            continue
        if suite == "audit":
            run(workspace, "diagnostics.verify")
            run(workspace, "choose.follow_up_verify", "follow_up/outputs")
            continue
        folder = ROOT / "runs"
        folder.mkdir(exist_ok=True)
        output = Path(mkdtemp(dir=folder, prefix=suite + "-"))
        options = ["--output", output, "--workers", args.workers]
        if suite in ("core", "smoke"):
            config = "full" if suite == "core" else "smoke"
            run(workspace, "choose", "--config", f"configs/{config}.json", *options, "full")
            run(workspace, "choose", "--output", output, "demo", "--task", "cliff-4-0")
        elif suite == "allocation":
            for stage in ("freeze", "test"):
                run(workspace, "choose.follow_up", *options, stage)
            run(workspace, "choose.follow_up_verify", output)
        elif suite == "failures":
            run(workspace, "choose.rubric_base", "--failure-cases", *options)
        elif suite == "literature":
            run(workspace, "choose.literature_benchmark", *options)
        print("Saved results in", output, flush=True)
    print("Passed:", args.suite)


if __name__ == "__main__":
    main()
