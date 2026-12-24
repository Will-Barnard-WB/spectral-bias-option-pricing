"""Baseline PINN training for the Black–Scholes call in log-moneyness.

Loss (survey Eq. 5, in x): mean squared PDE residual + lambda_0 * terminal (payoff) error
+ lambda_b * boundary error at the two edges of the domain, using the asymptotic call values
V = 0 (deep out of the money) and V = S_max - K e^{-r tau} (deep in the money).

Training: Adam with exponential learning-rate decay on fresh uniform random points every step
(Wang et al., 2023, Algorithm 1 and sec. 6.1; jaxpi defaults).

Checkpoints: the weights are saved at log-spaced steps (and at step 0), so the step-2
diagnostics can follow how each frequency is learned during training without retraining.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from bspinn.black_scholes import payoff, pde_residual
from bspinn.config import ExperimentConfig, ProblemConfig, TrainingConfig
from bspinn.experiment_log import RunLogger
from bspinn.networks import PricingNetwork


@dataclass
class Batch:
    """Points for one evaluation of the loss."""

    x_interior: torch.Tensor
    tau_interior: torch.Tensor
    x_terminal: torch.Tensor
    tau_boundary: torch.Tensor


def sample_batch(
    problem: ProblemConfig,
    n_interior: int,
    n_terminal: int,
    n_boundary: int,
    generator: torch.Generator,
    device: torch.device,
) -> Batch:
    """Uniform random points: interior (x, tau), terminal x at tau = 0, boundary tau."""

    def uniform(n: int, low: float, high: float) -> torch.Tensor:
        sample = torch.rand(n, generator=generator, dtype=torch.get_default_dtype())
        return (low + (high - low) * sample).to(device)

    return Batch(
        x_interior=uniform(n_interior, problem.x_min, problem.x_max),
        tau_interior=uniform(n_interior, 0.0, problem.maturity),
        x_terminal=uniform(n_terminal, problem.x_min, problem.x_max),
        tau_boundary=uniform(n_boundary, 0.0, problem.maturity),
    )


def residual(model: PricingNetwork, x: torch.Tensor, tau: torch.Tensor, problem: ProblemConfig):
    """PDE residual V_tau - L_x V at (x, tau), with derivatives by automatic differentiation."""
    x = x.detach().clone().requires_grad_(True)
    tau = tau.detach().clone().requires_grad_(True)
    V = model(x, tau)
    V_x, V_tau = torch.autograd.grad(V.sum(), (x, tau), create_graph=True)
    V_xx = torch.autograd.grad(V_x.sum(), x, create_graph=True)[0]
    return pde_residual(V, V_tau, V_x, V_xx, problem)


def boundary_values(tau: torch.Tensor, problem: ProblemConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Asymptotic call values at the two edges of the domain (survey Eq. 5).

    Lower edge, x_min (S = K e^{x_min}): V = 0, the call is far out of the money.
    Upper edge, x_max (S_max = K e^{x_max}): V = S_max - K e^{-r tau}, far in the money.
    These need no closed-form solution, unlike the exact Black-Scholes price.
    """
    lower = torch.zeros_like(tau)
    s_max = problem.strike * math.exp(problem.x_max)
    upper = s_max - problem.strike * torch.exp(-problem.rate * tau)
    return lower, upper


def pinn_loss(
    model: PricingNetwork, batch: Batch, problem: ProblemConfig, training: TrainingConfig
) -> tuple[torch.Tensor, dict[str, float]]:
    """Total loss and its three parts (unweighted) for logging."""
    loss_residual = residual(model, batch.x_interior, batch.tau_interior, problem).pow(2).mean()

    zeros = torch.zeros_like(batch.x_terminal)
    terminal_error = model(batch.x_terminal, zeros) - payoff(batch.x_terminal, problem)
    loss_terminal = terminal_error.pow(2).mean()

    tau = batch.tau_boundary
    lower, upper = boundary_values(tau, problem)
    x_lower = torch.full_like(tau, problem.x_min)
    x_upper = torch.full_like(tau, problem.x_max)
    error_lower = model(x_lower, tau) - lower
    error_upper = model(x_upper, tau) - upper
    loss_boundary = error_lower.pow(2).mean() + error_upper.pow(2).mean()

    total = (
        loss_residual
        + training.terminal_weight * loss_terminal
        + training.boundary_weight * loss_boundary
    )
    parts = {
        "loss": total.item(),
        "loss_residual": loss_residual.item(),
        "loss_terminal": loss_terminal.item(),
        "loss_boundary": loss_boundary.item(),
    }
    return total, parts


def checkpoint_steps(total_steps: int, n_checkpoints: int) -> list[int]:
    """Step 0 plus about n_checkpoints log-spaced steps from 10 to the last step."""
    if n_checkpoints <= 0:
        return []
    spaced = np.geomspace(10, total_steps, n_checkpoints).round().astype(int)
    return sorted({0, *(int(step) for step in spaced if step <= total_steps), total_steps})


def save_checkpoint(model: PricingNetwork, log: RunLogger, step: int) -> None:
    """Weights at one training step, in <run folder>/checkpoints/step_<step>.pt."""
    folder = log.run_dir / "checkpoints"
    folder.mkdir(exist_ok=True)
    torch.save(model.state_dict(), folder / f"step_{step:06d}.pt")


def train_pinn(
    model: PricingNetwork, config: ExperimentConfig, log: RunLogger, device: torch.device
) -> dict[str, float]:
    """Adam with smooth exponential decay; returns the training time and validation losses."""
    problem, training = config.problem, config.training
    generator = torch.Generator().manual_seed(config.seed)

    adam = torch.optim.Adam(model.parameters(), lr=training.learning_rate)
    decay = training.lr_decay_rate ** (1.0 / training.lr_decay_steps)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(adam, gamma=decay)

    save_at = set(checkpoint_steps(training.adam_steps, training.n_checkpoints))
    if 0 in save_at:
        save_checkpoint(model, log, 0)

    start = time.perf_counter()
    for step in range(1, training.adam_steps + 1):
        batch = sample_batch(
            problem,
            training.n_collocation,
            training.n_terminal,
            training.n_boundary,
            generator,
            device,
        )
        adam.zero_grad()
        loss, parts = pinn_loss(model, batch, problem, training)
        loss.backward()
        adam.step()
        scheduler.step()
        if step % training.log_every == 0 or step == training.adam_steps:
            log.log_metrics(step, lr=scheduler.get_last_lr()[0], **parts)
        if step in save_at:
            save_checkpoint(model, log, step)
    seconds = time.perf_counter() - start

    validation = validation_loss(model, problem, training, device)
    log.info(f"Adam {seconds:.0f}s, validation loss {validation['val_loss']:.3e}")
    return {"seconds": seconds, **validation}


VALIDATION_SEED = 20270101


def validation_loss(
    model: PricingNetwork, problem: ProblemConfig, training: TrainingConfig, device: torch.device
) -> dict[str, float]:
    """The loss on one fixed set of points, identical for every run (it has its own seed).

    This is the tuning criterion. It needs no exact solution, so tuning never looks at the
    near-expiry Greeks under test.
    """
    generator = torch.Generator().manual_seed(VALIDATION_SEED)
    batch = sample_batch(
        problem, training.n_validation, training.n_validation // 8, 1024, generator, device
    )
    _, parts = pinn_loss(model, batch, problem, training)
    return {f"val_{name}": value for name, value in parts.items()}
