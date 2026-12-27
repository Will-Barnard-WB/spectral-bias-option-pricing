"""Tests for expanding a sweep, applying the tuning rule and resuming."""

import json
from pathlib import Path

import pytest

from bspinn.config import save_config
from bspinn.sweep import Sweep, expand, find_results, load_sweep, select_winner, tuning_table

ROOT = Path(__file__).resolve().parents[1]
BASE = str(ROOT / "configs" / "base.yaml")


def row(name, price, loss, parameters=100, steps=6000):
    return {
        "name": name,
        "price_error_far": price,
        "val_loss": loss,
        "parameters": parameters,
        "adam_steps": steps,
    }


def finish(run, **results):
    """Write the files a finished run leaves behind."""
    folder = Path(run.config.output_dir) / run.config.name / f"run_seed{run.config.seed}"
    folder.mkdir(parents=True)
    save_config(run.config, folder / "config.yaml")
    (folder / "results.json").write_text(json.dumps(results))


def test_stage1_has_18_different_runs(monkeypatch):
    monkeypatch.chdir(ROOT)
    runs = expand(load_sweep("configs/sweeps/tuning_stage1.yaml"), [])
    assert len({run.config.name for run in runs}) == 18
    assert {run.config.training.learning_rate for run in runs} == {5e-4, 1e-3, 2e-3}


def test_stage2_uses_the_stage1_winner(monkeypatch):
    monkeypatch.chdir(ROOT)
    runs = expand(load_sweep("configs/sweeps/tuning_stage2.yaml"), ["network.width=128"])
    assert {run.config.training.adam_steps for run in runs} == {6000, 12000, 24000, 48000}
    assert all(run.config.network.width == 128 for run in runs)


def test_price_error_comes_first():
    assert select_winner([row("a", 0.010, 9.0), row("b", 0.012, 1.0)])["name"] == "a"


def test_validation_loss_decides_between_close_price_errors():
    assert select_winner([row("a", 0.0100, 9.0), row("b", 0.0105, 1.0)])["name"] == "b"


def test_ties_go_to_the_smaller_then_the_shorter_run():
    rows = [row("big", 0.0100, 1.0, parameters=900), row("small", 0.0105, 1.05)]
    assert select_winner(rows)["name"] == "small"
    rows = [row("long", 0.0100, 1.0, steps=24000), row("short", 0.0105, 1.05)]
    assert select_winner(rows)["name"] == "short"


def test_a_finished_run_is_reused_only_for_the_same_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sweep = Sweep("s", BASE, [0], {"network.depth": [3]})
    (run,) = expand(sweep, [])
    assert find_results(run) is None
    finish(run, val_loss=1.0)
    assert find_results(run) == {"val_loss": 1.0}
    (changed,) = expand(sweep, ["network.width=128"])
    assert find_results(changed) is None


def test_table_averages_seeds_and_ranks_diverged_runs_last(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runs = expand(Sweep("s", BASE, [0, 1], {"network.width": [64, 128]}), [])
    for run in runs:
        diverged = run.config.network.width == 64
        error = float("nan") if diverged else 0.01 * (1 + run.config.seed)
        prices = {f"price_error_tau{tau}": error for tau in (0.25, 0.5, 1.0)}
        finish(run, val_loss=1.0, parameters=10, seconds=60.0, **prices)
    rows = tuning_table(runs)
    assert [r["network.width"] for r in rows] == [128, 64]
    assert rows[0]["price_error_far"] == pytest.approx(0.015)
    assert not any("gamma" in key or "delta" in key for key in rows[0])