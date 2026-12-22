"""Tests for the exact Black–Scholes solution and the x-coordinate helpers.

Every PINN error in the project is measured against this module, so each formula
is checked in two independent ways: against a textbook value, and against
derivatives computed by automatic differentiation or finite differences.
"""

import math

import pytest
import torch

from bspinn.black_scholes import (
    asset_price,
    call_delta,
    call_gamma,
    call_price,
    greeks_from_x_derivatives,
    log_moneyness,
    payoff,
    pde_residual,
)
from bspinn.config import ProblemConfig

DTYPE = torch.float64
PROBLEM = ProblemConfig()


def grid(n: int = 201) -> tuple[torch.Tensor, torch.Tensor]:
    """Points spread over the domain, away from tau = 0 where the Greeks are undefined."""
    x = torch.linspace(PROBLEM.x_min, PROBLEM.x_max, n, dtype=DTYPE)
    tau = torch.linspace(0.01, PROBLEM.maturity, n, dtype=DTYPE)
    return x, tau


def derivative(output: torch.Tensor, wrt: torch.Tensor) -> torch.Tensor:
    """Pointwise derivative of output w.r.t. wrt, keeping the graph for second derivatives."""
    return torch.autograd.grad(output.sum(), wrt, create_graph=True)[0]


def test_price_matches_hull_example():
    # Hull (2022), worked example: S = 42, K = 40, r = 0.1, sigma = 0.2, T = 0.5 gives c = 4.76
    problem = ProblemConfig(strike=40.0, volatility=0.2, rate=0.1)
    x = log_moneyness(torch.tensor([42.0], dtype=DTYPE), problem)
    price = call_price(x, torch.tensor([0.5], dtype=DTYPE), problem)
    assert price.item() == pytest.approx(4.76, abs=5e-3)


def test_coordinate_conversions_are_inverse():
    x, _ = grid()
    assert torch.allclose(log_moneyness(asset_price(x, PROBLEM), PROBLEM), x)


def test_price_equals_payoff_at_expiry():
    x, _ = grid()
    tau = torch.zeros_like(x)
    assert torch.equal(call_price(x, tau, PROBLEM), payoff(x, PROBLEM))


def test_price_tends_to_payoff_just_before_expiry():
    x, _ = grid()
    tau = torch.full_like(x, 1e-10)
    assert torch.allclose(call_price(x, tau, PROBLEM), payoff(x, PROBLEM), atol=1e-6)


def test_exact_price_satisfies_the_pde_in_x():
    x, tau = torch.meshgrid(*grid(101), indexing="ij")
    x, tau = x.flatten().requires_grad_(True), tau.flatten().requires_grad_(True)
    V = call_price(x, tau, PROBLEM)
    V_x, V_tau = derivative(V, x), derivative(V, tau)
    V_xx = derivative(V_x, x)
    residual = pde_residual(V, V_tau, V_x, V_xx, PROBLEM)
    assert residual.abs().max().item() < 1e-10


def test_closed_form_greeks_match_autograd_in_S():
    x, tau = grid()
    S = asset_price(x, PROBLEM).requires_grad_(True)
    V = call_price(log_moneyness(S, PROBLEM), tau, PROBLEM)
    delta = derivative(V, S)
    gamma = derivative(delta, S)
    assert torch.allclose(delta, call_delta(x, tau, PROBLEM), atol=1e-12)
    assert torch.allclose(gamma, call_gamma(x, tau, PROBLEM), rtol=1e-10, atol=1e-12)


def test_chain_rule_conversion_recovers_greeks():
    x, tau = grid()
    x = x.requires_grad_(True)
    V = call_price(x, tau, PROBLEM)
    V_x = derivative(V, x)
    V_xx = derivative(V_x, x)
    delta, gamma = greeks_from_x_derivatives(V_x, V_xx, x, PROBLEM)
    assert torch.allclose(delta, call_delta(x, tau, PROBLEM), atol=1e-12)
    assert torch.allclose(gamma, call_gamma(x, tau, PROBLEM), rtol=1e-10, atol=1e-12)


def test_gamma_matches_finite_differences():
    x, tau = grid()
    S = asset_price(x, PROBLEM)
    h = 1e-4

    def price(s: torch.Tensor) -> torch.Tensor:
        return call_price(log_moneyness(s, PROBLEM), tau, PROBLEM)

    gamma_fd = (price(S + h) - 2 * price(S) + price(S - h)) / h**2
    assert torch.allclose(gamma_fd, call_gamma(x, tau, PROBLEM), rtol=1e-4, atol=1e-6)


def test_boundary_values_match_asymptotics():
    tau = torch.linspace(0.01, PROBLEM.maturity, 50, dtype=DTYPE)
    low = call_price(torch.full_like(tau, PROBLEM.x_min), tau, PROBLEM)
    high = call_price(torch.full_like(tau, PROBLEM.x_max), tau, PROBLEM)
    S_max = PROBLEM.strike * math.exp(PROBLEM.x_max)
    assert low.abs().max().item() < 1e-8
    assert torch.allclose(high, S_max - PROBLEM.strike * torch.exp(-PROBLEM.rate * tau), atol=1e-8)


def test_price_gradient_is_finite_at_expiry():
    x = torch.linspace(PROBLEM.x_min, PROBLEM.x_max, 11, dtype=DTYPE)
    tau = torch.zeros_like(x, requires_grad=True)
    call_price(x, tau, PROBLEM).sum().backward()
    assert torch.isfinite(tau.grad).all()


def test_greeks_reject_expiry():
    with pytest.raises(ValueError, match="tau > 0"):
        call_gamma(torch.zeros(3, dtype=DTYPE), torch.zeros(3, dtype=DTYPE), PROBLEM)
