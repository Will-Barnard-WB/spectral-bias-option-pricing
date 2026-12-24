"""Train the baseline PINN from a config file, then evaluate it against the exact solution.

Usage:
    python scripts/train.py --config configs/base.yaml
    python scripts/train.py --config configs/base.yaml --set seed=3 network.width=128
"""

import argparse

import torch

from bspinn.config import load_config
from bspinn.evaluate import evaluate, headline
from bspinn.experiment_log import RunLogger
from bspinn.networks import PricingNetwork
from bspinn.pinn import train_pinn
from bspinn.reproducibility import setup


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the baseline PINN.")
    parser.add_argument("--config", default="configs/base.yaml", help="path to a YAML config")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    config = load_config(args.config, overrides=args.set)
    device, dtype = setup(config)

    with RunLogger(config) as log:
        log.info(f"device: {device}, precision: {dtype}")
        model = PricingNetwork(config.network, config.problem).to(device)
        summary = train_pinn(model, config, log, device)

        results = evaluate(model, config.problem)
        n_params = sum(p.numel() for p in model.parameters())
        log.info(f"{n_params} parameters; {headline(results)}")
        log.save_results({**summary, **results, "parameters": n_params})
        torch.save(model.state_dict(), log.run_dir / "model.pt")


if __name__ == "__main__":
    main()
