import os
import random

import numpy as np
import torch

from bspinn.config import ExperimentConfig

DTYPES = {"float32": torch.float32, "float64": torch.float64}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def set_precision(name: str) -> torch.dtype:
    dtype = DTYPES[name]
    torch.set_default_dtype(dtype)
    return dtype


def select_device(name: str, dtype: torch.dtype) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "mps" and dtype == torch.float64:
        raise ValueError(
            "Apple's MPS backend does not support float64; use 'cpu' instead"
        )
    return torch.device(name)


def make_deterministic() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)


def setup(config: ExperimentConfig) -> tuple[torch.device, torch.dtype]:
    make_deterministic()
    dtype = set_precision(config.dtype)
    set_seed(config.seed)
    device = select_device(config.device, dtype)
    return device, dtype
