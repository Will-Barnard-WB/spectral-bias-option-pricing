"""Tests for configuration loading, reproducibility and run logging."""

import json
from pathlib import Path

import pytest
import torch

from bspinn.config import config_from_dict, load_config
from bspinn.experiment_log import RunLogger
from bspinn.reproducibility import set_seed, setup

BASE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def test_base_config_loads_with_float64():
    config = load_config(BASE_CONFIG)
    assert config.dtype == "float64"
    assert config.network.input_coord == "x"


def test_override_parses_scientific_notation_as_float():
    config = load_config(BASE_CONFIG, overrides=["training.learning_rate=1e-3"])
    assert config.training.learning_rate == pytest.approx(1e-3)
    assert isinstance(config.training.learning_rate, float)


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError, match="unknown TrainingConfig keys"):
        config_from_dict({"training": {"learning_rte": 1e-3}})


def test_invalid_domain_is_rejected():
    with pytest.raises(ValueError, match="must contain the strike"):
        config_from_dict({"problem": {"x_min": 0.1}})


def test_same_seed_gives_same_numbers():
    set_seed(0)
    first = torch.randn(5)
    set_seed(0)
    second = torch.randn(5)
    assert torch.equal(first, second)


def test_setup_sets_default_precision():
    config = config_from_dict({"dtype": "float64", "device": "cpu"})
    _, dtype = setup(config)
    assert torch.get_default_dtype() == torch.float64
    assert dtype == torch.float64


def test_run_logger_writes_expected_files(tmp_path):
    config = config_from_dict({"name": "test", "output_dir": str(tmp_path)})
    with RunLogger(config) as log:
        log.log_metrics(step=1, loss=torch.tensor(0.5))
        log.save_results({"loss": 0.5})

    for filename in (
        "config.yaml",
        "metadata.json",
        "run.log",
        "metrics.jsonl",
        "results.json",
    ):
        assert (log.run_dir / filename).exists()
    record = json.loads((log.run_dir / "metrics.jsonl").read_text().strip())
    assert record == {"step": 1, "loss": 0.5}
