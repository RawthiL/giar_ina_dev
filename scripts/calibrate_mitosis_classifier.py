"""
Usage:
    uv run python scripts/calibrate_mitosis_classifier.py --experiment experiments/mitosis_classifier/phase5_real_only
"""

import argparse
import logging
from pathlib import Path

from allium_cepa_classifier.training.mitosis_calibrator import run_mitosis_calibration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment",
        required=True,
        type=Path,
        help="Path to experiment directory, e.g. experiments/mitosis_classifier/phase5_real_only",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Config snapshot to use (default: <experiment>/config.yaml, then used_config.yaml)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.experiment / "calibrate.log"),
        ],
    )

    metrics = run_mitosis_calibration(args.experiment, config_path=args.config)
    print(f"ECE before: {metrics['ece_before']:.4f}  after: {metrics['ece_after']:.4f}")
    print(f"NLL  before: {metrics['nll_before']:.4f}  after: {metrics['nll_after']:.4f}")
    print(f"Temperature: {metrics['temperature']}")


if __name__ == "__main__":
    main()
