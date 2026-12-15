from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch

from bspinn.config import ExperimentConfig, save_config


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def collect_metadata() -> dict[str, Any]:
    status = _git("status", "--porcelain")
    return {
        "started": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cuda_device": torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else None,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_uncommitted_changes": bool(status) if status is not None else None,
    }


def _to_number(value: Any) -> Any:
    if isinstance(value, (torch.Tensor, np.generic)):
        return value.item()
    return value


class RunLogger:
    def __init__(self, config: ExperimentConfig) -> None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_dir = (
            Path(config.output_dir) / config.name / f"{timestamp}_seed{config.seed}"
        )
        self.run_dir.mkdir(parents=True, exist_ok=False)

        save_config(config, self.run_dir / "config.yaml")
        self._write_json("metadata.json", collect_metadata())

        self._logger = logging.getLogger(f"bspinn.{config.name}.{self.run_dir.name}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False

        formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
        for handler in (
            logging.StreamHandler(),
            logging.FileHandler(self.run_dir / "run.log"),
        ):
            handler.setFormatter(formatter)
            self._logger.addHandler(handler)

    def info(self, message: str) -> None:
        self._logger.info(message)

    def log_metrics(self, step: int, **metrics: Any) -> None:
        """Append one line of metrics, e.g. log_metrics(100, loss=0.3, gamma_error=0.6)."""
        record = {
            "step": step,
            **{key: _to_number(value) for key, value in metrics.items()},
        }
        with open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    def save_results(self, results: dict[str, Any]) -> None:
        self._write_json(
            "results.json", {key: _to_number(value) for key, value in results.items()}
        )

    def close(self) -> None:
        """Detach and close the log handlers."""
        for handler in list(self._logger.handlers):
            handler.close()
            self._logger.removeHandler(handler)

    def _write_json(self, filename: str, data: dict[str, Any]) -> None:
        with open(self.run_dir / filename, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
