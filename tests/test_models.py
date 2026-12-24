"""Tests for the network, the PINN loss and the evaluation.

The strongest checks plug the exact Black–Scholes solution in where the network would be:
the exact price must give a zero PINN loss and near-zero errors.
"""

import math

import pytest
import torch
from torch import nn

from bspinn.black_scholes import call_price
from bspinn.config import NetworkConfig, ProblemConfig, TrainingConfig
from bspinn.evaluate import evaluate
from bspinn.networks import MLP, PricingNetwork, scale_to_unit
from bspinn.pinn import boundary_values, checkpoint_steps, pinn_loss, sample_batch

torch.set_default_dtype(torch.float64)
PROBLEM = ProblemConfig()
CPU = torch.device("cpu")


class ExactModel(nn.Module):
    """The exact solution dressed up as a model, for checking the loss and the metrics."""

    def __init__(self, problem: ProblemConfig) -> None:
        super().__init__()
        self.problem = problem

    def forward(self, x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        return call_price(x, tau, self.problem)


def test_glorot_initialisation_and_zero_biases():
    torch.manual_seed(0)
    mlp = MLP(2, 256, 3)
    hidden = mlp.layers[2]
    expected_std = math.sqrt(2.0 / (256 + 256))
    assert hidden.weight.std().item() == pytest.approx(expected_std, rel=0.05)
    assert all(layer.bias.abs().max() == 0 for layer in mlp.layers if isinstance(layer, nn.Linear))


def test_inputs_are_scaled_to_unit_interval():
    edges = torch.tensor([PROBLEM.x_min, PROBLEM.x_max])
    assert torch.allclose(
        scale_to_unit(edges, PROBLEM.x_min, PROBLEM.x_max), torch.tensor([-1.0, 1.0])
    )


def test_network_maps_points_to_one_price_each():
    model = PricingNetwork(NetworkConfig(), PROBLEM)
    x, tau = torch.zeros(5), torch.full((5,), 0.5)
    assert model(x, tau).shape == (5,)


def test_pinn_loss_is_near_zero_for_the_exact_solution():
    # Not exactly zero: the exact price differs from the asymptotic boundary values by ~1e-10.
    batch = sample_batch(PROBLEM, 512, 128, 64, torch.Generator().manual_seed(0), CPU)
    loss, _ = pinn_loss(ExactModel(PROBLEM), batch, PROBLEM, TrainingConfig())
    assert loss.item() < 1e-12


def test_asymptotic_boundary_values_match_the_exact_price_at_the_edges():
    tau = torch.linspace(0.0, 1.0, 11)
    lower, upper = boundary_values(tau, PROBLEM)
    exact_lower = call_price(torch.full_like(tau, PROBLEM.x_min), tau, PROBLEM)
    exact_upper = call_price(torch.full_like(tau, PROBLEM.x_max), tau, PROBLEM)
    assert torch.allclose(lower, exact_lower, atol=1e-8)
    assert torch.allclose(upper, exact_upper, atol=1e-8)


def test_samples_lie_in_the_domain():
    batch = sample_batch(PROBLEM, 1000, 100, 100, torch.Generator().manual_seed(0), CPU)
    assert batch.x_interior.min() >= PROBLEM.x_min and batch.x_interior.max() <= PROBLEM.x_max
    assert batch.tau_interior.min() >= 0 and batch.tau_interior.max() <= PROBLEM.maturity


def test_evaluation_of_the_exact_solution_has_no_error():
    results = evaluate(ExactModel(PROBLEM), PROBLEM, taus=(0.02, 0.5))
    errors = [value for key, value in results.items() if "error" in key]
    assert max(errors) < 1e-8
    assert results["gamma_peak_ratio_tau0.02"] == pytest.approx(1.0)


def test_checkpoints_include_start_and_end_and_are_log_spaced():
    steps = checkpoint_steps(6000, 12)
    assert steps[0] == 0 and steps[-1] == 6000
    assert steps == sorted(set(steps))
    assert steps[1] == 10 and len(steps) == 13
