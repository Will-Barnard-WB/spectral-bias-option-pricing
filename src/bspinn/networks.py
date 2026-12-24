"""The baseline PINN network: V(x, tau) from a fully connected tanh network.

Design sources (docs/design-decisions.md has the full table):
- fully connected tanh network with inputs scaled to [-1, 1]: Raissi et al. (2019) and their
  code (github.com/maziarraissi/PINNs); Wang et al. (2023, sec. 3-4)
- Glorot (Xavier) normal weights with zero biases: Raissi's code; Rathore et al. (2024) code
  (github.com/pratikrathore8/opt_for_pinns, `init_weights`); Wang et al. (2023, sec. 4.1)
"""

from __future__ import annotations

import torch
from torch import nn

from bspinn.config import NetworkConfig, ProblemConfig


def scale_to_unit(value: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """Map [low, high] linearly onto [-1, 1]."""
    return 2.0 * (value - low) / (high - low) - 1.0


class MLP(nn.Module):
    """`depth` hidden tanh layers of `width` units, then a linear output."""

    def __init__(self, in_dim: int, width: int, depth: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        features = in_dim
        for _ in range(depth):
            layers += [nn.Linear(features, width), nn.Tanh()]
            features = width
        layers.append(nn.Linear(features, 1))
        self.layers = nn.Sequential(*layers)
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs).squeeze(-1)


class PricingNetwork(nn.Module):
    """The PINN price V(x, tau): both inputs scaled to [-1, 1], then the MLP."""

    def __init__(self, network: NetworkConfig, problem: ProblemConfig) -> None:
        super().__init__()
        self.problem = problem
        self.mlp = MLP(2, network.width, network.depth)

    def forward(self, x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        p = self.problem
        inputs = torch.stack(
            [scale_to_unit(x, p.x_min, p.x_max), scale_to_unit(tau, 0.0, p.maturity)], dim=-1
        )
        return self.mlp(inputs)
