"""Exact Black–Scholes solution for a European call, in log-moneyness coordinates.

Every quantity is a function of log-moneyness x = ln(S/K) and time to expiry tau,
the coordinates the PINN is trained in. The closed form (Black and Scholes, 1973;
Hull, 2022, ch. 15) is the ground truth for every error reported in the project.

In x the Black–Scholes operator has constant coefficients:
    L_x V = 1/2 sigma^2 V_xx + (r - 1/2 sigma^2) V_x - r V,
and the PDE in time to expiry is V_tau = L_x V, with V(x, 0) = K (e^x - 1)^+.
"""

from __future__ import annotations

import math

import torch

from bspinn.config import ProblemConfig


def asset_price(x: torch.Tensor, problem: ProblemConfig) -> torch.Tensor:
    """Convert log-moneyness x = ln(S/K) to the asset price S = K e^x."""
    return problem.strike * torch.exp(x)


def log_moneyness(S: torch.Tensor, problem: ProblemConfig) -> torch.Tensor:
    """Convert the asset price S to log-moneyness x = ln(S/K)."""
    return torch.log(S / problem.strike)


def payoff(x: torch.Tensor, problem: ProblemConfig) -> torch.Tensor:
    """Call payoff at expiry, (S - K)^+ = K (e^x - 1)^+."""
    return problem.strike * torch.clamp(torch.exp(x) - 1.0, min=0.0)


def _d1_d2(x, tau, problem):
    """The standard d1 and d2 of the Black–Scholes formula, written in x; needs tau > 0."""
    sigma, r = problem.volatility, problem.rate
    vol_sqrt_tau = sigma * torch.sqrt(tau)
    d1 = (x + (r + 0.5 * sigma**2) * tau) / vol_sqrt_tau
    return d1, d1 - vol_sqrt_tau


def _normal_pdf(z):
    """Standard normal density phi(z)."""
    return torch.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi)


def call_price(x, tau, problem):
    """Exact call price V(x, tau), equal to the payoff at tau = 0."""
    expired = tau <= 0
    safe_tau = torch.where(expired, torch.ones_like(tau), tau)
    d1, d2 = _d1_d2(x, safe_tau, problem)
    S = asset_price(x, problem)
    discount = torch.exp(-problem.rate * safe_tau)
    price = S * torch.special.ndtr(d1) - problem.strike * discount * torch.special.ndtr(d2)
    return torch.where(expired, payoff(x, problem), price)


def _require_positive_tau(tau):
    if (tau <= 0).any():
        raise ValueError(
            "the Greeks are only defined for tau > 0 (Gamma is a point mass at expiry)"
        )


def call_delta(x, tau, problem):
    """Exact Delta = dV/dS = N(d1), for tau > 0."""
    _require_positive_tau(tau)
    d1, _ = _d1_d2(x, tau, problem)
    return torch.special.ndtr(d1)


def call_gamma(x, tau, problem):
    """Exact Gamma = d^2V/dS^2 = phi(d1) / (S sigma sqrt(tau)), for tau > 0."""
    _require_positive_tau(tau)
    d1, _ = _d1_d2(x, tau, problem)
    S = asset_price(x, problem)
    return _normal_pdf(d1) / (S * problem.volatility * torch.sqrt(tau))


def greeks_from_x_derivatives(V_x, V_xx, x, problem):
    """Convert derivatives in x to Delta and Gamma in S, by the chain rule with dx/dS = 1/S. ..."""
    S = asset_price(x, problem)
    return V_x / S, (V_xx - V_x) / S**2


def pde_residual(V, V_tau, V_x, V_xx, problem):
    """Black–Scholes residual in x: V_tau - [1/2 sigma^2 V_xx + (r - 1/2 sigma^2) V_x - r V]."""
    sigma, r = problem.volatility, problem.rate
    return V_tau - (0.5 * sigma**2 * V_xx + (r - 0.5 * sigma**2) * V_x - r * V)
