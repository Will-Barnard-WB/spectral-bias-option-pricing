"""Hyperparameter sweeps: expand a grid into runs, collect the results, pick the winner.

Tuning rule, fixed before looking at any run:
1. lowest price error far from expiry (relative L2, mean over tau = 0.25, 0.5 and 1);
2. among settings within 10% of the best, lowest validation loss;
3. among settings within 10% of that, the cheapest: fewest parameters, then fewest steps.

Near-expiry errors, Delta and Gamma are never used: they are what the project measures.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from bspinn.config import ExperimentConfig, load_config

TUNING_TAUS = (0.25, 0.5, 1.0)
TOLERANCE = 0.10


@dataclass
class Sweep:
    """A sweep file: every combination of the grid values is run once per seed."""

    name: str
    base: str
    seeds: list[int]
    grid: dict[str, list[Any]]


@dataclass
class Run:
    """One training run: its grid setting, the overrides that define it and the full config."""

    setting: dict[str, Any]
    overrides: list[str]
    config: ExperimentConfig


def load_sweep(path: str | Path) -> Sweep:
    with open(path, encoding="utf-8") as file:
        return Sweep(**yaml.safe_load(file))


def expand(sweep: Sweep, extra: list[str]) -> list[Run]:
    """Every run in the sweep; `extra` holds --set overrides applied to all of them."""
    runs = []
    for values in itertools.product(*sweep.grid.values()):
        setting = dict(zip(sweep.grid, values, strict=True))
        name = "_".join(f"{key.split('.')[-1]}-{value}" for key, value in setting.items())
        for seed in sweep.seeds:
            overrides = [
                *extra,
                *(f"{key}={value}" for key, value in setting.items()),
                f"seed={seed}",
                f"name={name}",
                f"output_dir=outputs/{sweep.name}",
            ]
            runs.append(Run(setting, overrides, load_config(sweep.base, overrides)))
    return runs


def find_results(run: Run) -> dict[str, float] | None:
    """Results of a finished run with exactly this config, or None if it still has to run."""
    folder = Path(run.config.output_dir) / run.config.name
    for path in sorted(folder.glob("*/results.json"), reverse=True):
        if load_config(path.parent / "config.yaml") == run.config:
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def tuning_table(runs: list[Run]) -> list[dict[str, Any]]:
    """One row per setting, averaged over its finished seeds, best price error first."""
    finished: dict[str, list[tuple[Run, dict[str, float]]]] = {}
    for run in runs:
        results = find_results(run)
        if results is not None:
            finished.setdefault(run.config.name, []).append((run, results))

    rows = []
    for name, group in finished.items():
        run, first = group[0]

        def average(key: str, group=group) -> float:
            value = mean(results[key] for _, results in group)
            return value if math.isfinite(value) else math.inf  # a diverged run ranks last

        rows.append(
            {
                "name": name,
                **run.setting,
                "n_seeds": len(group),
                "price_error_far": mean(average(f"price_error_tau{t}") for t in TUNING_TAUS),
                "val_loss": average("val_loss"),
                "parameters": first["parameters"],
                "adam_steps": run.config.training.adam_steps,
                "minutes": average("seconds") / 60,
            }
        )
    return sorted(rows, key=lambda row: row["price_error_far"])


def select_winner(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply the tuning rule at the top of this file."""

    def close_to_best(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
        best = min(row[key] for row in rows)
        return [row for row in rows if row[key] <= best * (1 + TOLERANCE)]

    shortlist = close_to_best(rows, "price_error_far")
    shortlist = close_to_best(shortlist, "val_loss")
    return min(shortlist, key=lambda row: (row["parameters"], row["adam_steps"]))