"""Train every setting in a sweep file in parallel, then print the table and the winner.

Usage:
    python scripts/sweep.py --sweep configs/sweeps/tuning_stage1.yaml --workers 4

Finished runs are skipped, so an interrupted sweep continues where it stopped.
"""

import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from bspinn.sweep import Run, expand, find_results, load_sweep, select_winner, tuning_table

ONE_THREAD = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}


def train(run: Run, base: str) -> bool:
    """Run scripts/train.py in its own process, on one thread; True if it succeeded."""
    command = [sys.executable, "scripts/train.py", "--config", base, "--set", *run.overrides]
    process = subprocess.run(
        command, env={**os.environ, **ONE_THREAD}, capture_output=True, text=True, check=False
    )
    if process.returncode != 0:
        print(process.stderr[-2000:], file=sys.stderr)
    return process.returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a tuning sweep.")
    parser.add_argument("--sweep", required=True, help="path to a sweep YAML file")
    parser.add_argument("--workers", type=int, default=4, help="runs at the same time")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    sweep = load_sweep(args.sweep)
    runs = expand(sweep, args.set)
    todo = [run for run in runs if find_results(run) is None]
    print(f"{len(runs)} runs, {len(todo)} still to do", flush=True)

    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(train, run, sweep.base): run for run in todo}
        for done, job in enumerate(as_completed(jobs), start=1):
            run = jobs[job]
            status = "done" if job.result() else "FAILED"
            failed += status == "FAILED"
            print(f"[{done}/{len(todo)}] {run.config.name} seed {run.config.seed}: {status}")
            sys.stdout.flush()
    if failed:
        sys.exit(f"{failed} runs failed; run the same command again to retry them")

    rows = tuning_table(runs)
    with open(Path("outputs") / sweep.name / "summary.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'setting':<44}{'price error':>12}{'val loss':>11}{'params':>9}{'minutes':>9}")
    for row in rows:
        print(
            f"{row['name']:<44}{100 * row['price_error_far']:>11.3f}%{row['val_loss']:>11.2e}"
            f"{row['parameters']:>9}{row['minutes']:>9.1f}"
        )
    winner = select_winner(rows)
    settings = " ".join(f"{key}={winner[key]}" for key in sweep.grid)
    print(f"\nwinner: --set {settings}")


if __name__ == "__main__":
    main()