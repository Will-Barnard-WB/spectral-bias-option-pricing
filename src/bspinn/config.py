"""Experiment configuration.

Every run is described by one ExperimentConfig, read from a YAML file. The
config is grouped into the problem being solved, the network and the training
set-up, so that a single file records everything needed to repeat a run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ProblemConfig:
    """European call under Black–Scholes, on a log-moneyness domain x = ln(S/K)."""

    strike: float = 1.0
    volatility: float = 0.2
    rate: float = 0.05
    maturity: float = 1.0
    x_min: float = -1.2
    x_max: float = 1.2

    def __post_init__(self) -> None:
        if self.strike <= 0 or self.volatility <= 0 or self.maturity <= 0:
            raise ValueError("strike, volatility and maturity must be positive")
        if not self.x_min < 0 < self.x_max:
            raise ValueError("the domain must contain the strike, i.e. x_min < 0 < x_max")


@dataclass
class NetworkConfig:
    """Fully connected tanh network that maps (x, tau) to the option price."""

    width: int = 64
    depth: int = 3


@dataclass
class TrainingConfig:
    """Adam with exponential learning-rate decay; sampled points, loss weights, checkpoints."""

    learning_rate: float = 1.0e-3
    lr_decay_rate: float = 0.9
    lr_decay_steps: int = 2000
    adam_steps: int = 6000
    n_collocation: int = 2048
    n_terminal: int = 256
    n_boundary: int = 256
    terminal_weight: float = 10.0
    boundary_weight: float = 10.0
    log_every: int = 100
    n_validation: int = 16384
    n_checkpoints: int = 12


@dataclass
class ExperimentConfig:
    """A complete, reproducible description of one training run."""

    name: str = "baseline"
    seed: int = 0
    dtype: str = "float64"
    device: str = "auto"
    output_dir: str = "outputs"
    problem: ProblemConfig = field(default_factory=ProblemConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self) -> None:
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be 'float32' or 'float64'")


_SECTIONS = {
    "problem": ProblemConfig,
    "network": NetworkConfig,
    "training": TrainingConfig,
}
_CASTS = {"float": float, "int": int, "str": str}


def _build(cls: type, data: dict[str, Any]) -> Any:
    """Create a dataclass from a dictionary, rejecting unknown keys and casting types."""
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs = {}
    for key, value in data.items():
        cast = _CASTS.get(known[key].type)
        kwargs[key] = cast(value) if cast is not None else value
    return cls(**kwargs)


def config_from_dict(data: dict[str, Any]) -> ExperimentConfig:
    """Build an ExperimentConfig from a nested dictionary such as a parsed YAML file."""
    data = dict(data)
    for section, section_cls in _SECTIONS.items():
        data[section] = _build(section_cls, data.get(section) or {})
    return _build(ExperimentConfig, data)


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply command-line overrides of the form 'training.learning_rate=1e-3'."""
    for override in overrides:
        path, _, raw_value = override.partition("=")
        if not raw_value:
            raise ValueError(f"override '{override}' must have the form key=value")
        *parents, leaf = path.split(".")
        node = data
        for parent in parents:
            node = node.setdefault(parent, {})
        node[leaf] = yaml.safe_load(raw_value)
    return data


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    """Read a YAML config file, apply any overrides and return a validated config."""
    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    data = apply_overrides(data, overrides or [])
    return config_from_dict(data)


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    """Write the fully resolved config, so a run can be repeated from its own folder."""
    with open(path, "w", encoding="utf-8") as file:
        yaml.safe_dump(asdict(config), file, sort_keys=False)
