#!/usr/bin/env python3
"""
Zero-shot baseline evaluation — evaluates the raw pre-trained model
WITHOUT any fine-tuning.

This is the standard "baseline" in most research papers:
it shows how well the model performs out-of-the-box.

Usage:
    python scripts/run_zeroshot_baseline.py
    python scripts/run_zeroshot_baseline.py --config configs/default.yaml
    python scripts/run_zeroshot_baseline.py --datasets cti_mcq cybermetric
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import load_config
from src.data.dataset_loader import get_combined_dataset_splits
from src.evaluation.evaluator import evaluate_all_datasets
from src.inference.predictor import CyberMCQPredictor
from src.utils.logging_utils import setup_logging
from src.utils.reproducibility import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-shot baseline: evaluate raw pre-trained model (no fine-tuning)"
    )
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file")
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="Datasets to evaluate (default: all from config)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: outputs/zeroshot_baseline)")
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = load_config(config_path=args.config, project_root=str(_PROJECT_ROOT))

    setup_logging(
        log_dir=cfg.experiment.logging_dir,
        experiment_name=cfg.experiment.name + "_zeroshot",
    )
    set_seed(cfg.experiment.seed)

    logger = logging.getLogger(__name__)

    output_dir = args.output_dir or str(
        Path(cfg.experiment.output_dir) / "zeroshot_baseline"
    )

    logger.info("=" * 70)
    logger.info("ZERO-SHOT BASELINE EVALUATION")
    logger.info("  Model     : %s", cfg.model.name)
    logger.info("  Datasets  : %s", args.datasets or cfg.evaluation.datasets)
    logger.info("  Output    : %s", output_dir)
    logger.info("  NOTE: No fine-tuning — raw pre-trained model")
    logger.info("=" * 70)

    # Use the HuggingFace model directly (no fine-tuned model_path)
    # model_path = base model name → loads from HuggingFace cache
    predictor = CyberMCQPredictor(
        model_path=cfg.model.name,           # Load original pre-trained model
        base_model_name=cfg.model.name,
        is_lora=False,
        quantization="none",
        max_new_tokens=cfg.evaluation.max_new_tokens,
    )

    logger.info("Loading identical 30/70 dataset splits for fair baseline comparison...")
    train_ratio = getattr(cfg.data, "train_fraction", 0.3)
    raw_splits = get_combined_dataset_splits(
        cfg=cfg,
        seed=cfg.experiment.seed,
        train_ratio=train_ratio,
    )

    eval_datasets_dict = {
        "cti_mcq_70": raw_splits["test"].filter(lambda x: x["source"] == "cti_mcq"),
        "cybermetric_70": raw_splits["test"].filter(lambda x: x["source"] == "cybermetric"),
        "seceval_70": raw_splits["test"].filter(lambda x: x["source"] == "seceval"),
        "combined_70": raw_splits["test"],
    }

    eval_results = evaluate_all_datasets(
        predictor=predictor,
        cfg=cfg,
        output_dir=output_dir,
        datasets_dict=eval_datasets_dict,
    )

    logger.info("=" * 70)
    logger.info("ZERO-SHOT BASELINE COMPLETE")
    for name, res in eval_results.items():
        logger.info("  %-15s  accuracy = %.4f  (%d samples)",
                    name, res["accuracy"], res["num_samples"])
    logger.info("Results saved to: %s", output_dir)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
