import argparse

import torch

from bspinn.config import load_config
from bspinn.experiment_log import RunLogger
from bspinn.reproducibility import setup


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the experiment set-up.")
    parser.add_argument(
        "--config", default="configs/base.yaml", help="path to a YAML config"
    )
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="override config values, e.g. training.learning_rate=1e-3",
    )
    args = parser.parse_args()

    config = load_config(args.config, overrides=args.set)
    device, dtype = setup(config)

    with RunLogger(config) as log:
        log.info(f"run folder: {log.run_dir}")
        log.info(f"device: {device}, precision: {dtype}")
        sample = torch.randn(3, device=device)
        log.info(f"first random numbers for seed {config.seed}: {sample.tolist()}")
        log.log_metrics(step=0, sample_mean=sample.mean())
        log.save_results({"sample_mean": sample.mean()})


if __name__ == "__main__":
    main()
