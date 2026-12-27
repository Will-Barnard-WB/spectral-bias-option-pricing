"""Mean and standard deviation over seeds of every error, by time to expiry (objective O1).

Usage:
    python scripts/seed_table.py --sweep configs/sweeps/baseline_seeds.yaml
"""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

from bspinn.evaluate import EVAL_TAUS
from bspinn.sweep import expand, find_results, load_sweep

METRICS = ("price_error", "delta_error", "gamma_error", "gamma_peak_ratio")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise the baseline seed runs.")
    parser.add_argument("--sweep", default="configs/sweeps/baseline_seeds.yaml")
    args = parser.parse_args()

    sweep = load_sweep(args.sweep)
    found = [find_results(run) for run in expand(sweep, [])]
    results = [result for result in found if result is not None]
    if len(results) < 2:
        raise SystemExit(f"only {len(results)} finished runs, need at least 2")

    rows = []
    for where in [*(f"tau{tau}" for tau in EVAL_TAUS), "window"]:
        row = {"where": where}
        for metric in METRICS:
            key = f"{metric}_{where}"
            if key in results[0]:  # the window has no peak ratio
                values = [result[key] for result in results]
                row[f"{metric}_mean"], row[f"{metric}_sd"] = mean(values), stdev(values)
        rows.append(row)

    with open(Path("outputs") / sweep.name / "errors.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"mean ± sd over {len(results)} seeds; errors are relative L2 in %")
    print(f"{'':<10}{'price':>15}{'delta':>15}{'gamma':>15}{'gamma peak':>15}")
    for row in rows:
        cells = []
        for metric in METRICS:
            scale, digits = (1, 2) if metric == "gamma_peak_ratio" else (100, 1)
            if f"{metric}_mean" in row:
                average, spread = scale * row[f"{metric}_mean"], scale * row[f"{metric}_sd"]
                cells.append(f"{average:.{digits}f} ± {spread:.{digits}f}")
            else:
                cells.append("-")
        print(f"{row['where']:<10}" + "".join(f"{cell:>15}" for cell in cells))


if __name__ == "__main__":
    main()