"""Price, Delta and Gamma errors against the exact Black–Scholes solution (FR3).

Any model is evaluated as a function V(x, tau); its Greeks come from automatic
differentiation in x and the chain rule, exactly as for the exact solution.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from bspinn.black_scholes import (
    call_delta,
    call_gamma,
    call_price,
    greeks_from_x_derivatives,
    log_moneyness,
)
from bspinn.config import ProblemConfig

PriceFunction = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

EVAL_TAUS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
SLICE_MONEYNESS = (0.8, 1.2)
WINDOW_HALF_WIDTH = 0.05
WINDOW_MAX_TAU = 0.05


def model_greeks(
    price_fn: PriceFunction, x: torch.Tensor, tau: torch.Tensor, problem: ProblemConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Price, Delta and Gamma of a model by autograd in x, then the chain rule to S."""
    x = x.detach().clone().requires_grad_(True)
    V = price_fn(x, tau)
    V_x = torch.autograd.grad(V.sum(), x, create_graph=True)[0]
    V_xx = torch.autograd.grad(V_x.sum(), x)[0]
    delta, gamma = greeks_from_x_derivatives(V_x.detach(), V_xx, x.detach(), problem)
    return V.detach(), delta, gamma


def relative_l2(estimate: torch.Tensor, exact: torch.Tensor) -> float:
    return (torch.linalg.norm(estimate - exact) / torch.linalg.norm(exact)).item()


def _errors(price_fn, x, tau, problem) -> dict[str, float]:
    V, delta, gamma = model_greeks(price_fn, x, tau, problem)
    return {
        "price": relative_l2(V, call_price(x, tau, problem)),
        "delta": relative_l2(delta, call_delta(x, tau, problem)),
        "gamma": relative_l2(gamma, call_gamma(x, tau, problem)),
    }


def evaluate(
    price_fn: PriceFunction,
    problem: ProblemConfig,
    taus: tuple[float, ...] = EVAL_TAUS,
    n_points: int = 401,
) -> dict[str, float]:
    """Relative L2 errors per tau slice over S/K in [0.8, 1.2], plus the FR3 window.

    Slices: price, Delta and Gamma error and the Gamma peak ratio at each tau.
    Window: |S/K - 1| <= 0.05 and 0 < tau <= 0.05, pooled over a 41 x 20 grid (FR3).
    """
    dtype = torch.get_default_dtype()
    results: dict[str, float] = {}
    low, high = SLICE_MONEYNESS
    S = torch.linspace(low * problem.strike, high * problem.strike, n_points, dtype=dtype)
    x = log_moneyness(S, problem)
    for t in taus:
        tau = torch.full_like(x, t)
        for name, value in _errors(price_fn, x, tau, problem).items():
            results[f"{name}_error_tau{t}"] = value
        _, _, gamma = model_greeks(price_fn, x, tau, problem)
        results[f"gamma_peak_ratio_tau{t}"] = (
            gamma.max() / call_gamma(x, tau, problem).max()
        ).item()

    S_window = torch.linspace(
        (1 - WINDOW_HALF_WIDTH) * problem.strike, (1 + WINDOW_HALF_WIDTH) * problem.strike, 41
    )
    tau_window = torch.linspace(WINDOW_MAX_TAU / 20, WINDOW_MAX_TAU, 20)
    S_grid, tau_grid = torch.meshgrid(S_window.to(dtype), tau_window.to(dtype), indexing="ij")
    x_grid = log_moneyness(S_grid.flatten(), problem)
    for name, value in _errors(price_fn, x_grid, tau_grid.flatten(), problem).items():
        results[f"{name}_error_window"] = value
    return results


def headline(results: dict[str, float]) -> str:
    """One-line summary for logs: Gamma error at a few maturities and in the FR3 window."""
    parts = [
        f"G@{t}: {100 * results[f'gamma_error_tau{t}']:.1f}%"
        for t in (0.02, 0.05, 0.1, 0.5)
        if f"gamma_error_tau{t}" in results
    ]
    parts.append(f"window G: {100 * results['gamma_error_window']:.1f}%")
    return ", ".join(parts)
