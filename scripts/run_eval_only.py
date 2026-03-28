#!/usr/bin/env python3
"""
Standalone evaluation script — loads a saved model and evaluates on all
configured datasets WITHOUT re-training.

This avoids the OOM that happens inside HuggingFace Trainer.evaluate()
(which accumulates all logits in memory). Instead we use the generative
CyberMCQPredictor which runs sample-by-sample / small-batch inference
under torch.no_grad().

Usage
-----
# Evaluate the baseline model (uses paths from config):
    python scripts/run_eval_only.py

# Point to a specific saved model directory:
    python scripts/run_eval_only.py --model_path E:/slmCyber/models/baseline

# Evaluate only specific datasets:
    python scripts/run_eval_only.py --datasets cti_mcq cybermetric

# Use a custom config:
    python scripts/run_eval_only.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import load_config
from src.evaluation.evaluator import evaluate_all_datasets
from src.inference.predictor import CyberMCQPredictor
from src.utils.logging_utils import setup_logging
from src.utils.reproducibility import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run evaluation only (no training) on saved model"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--model_path", type=str, default=None,
        help="Path to saved model directory. "
             "Defaults to cfg.baseline_model_dir from the config.",
    )
    parser.add_argument(
        "--is_lora", action="store_true",
        help="Set if the model_path contains LoRA adapter weights.",
    )
    parser.add_argument(
        "--quantization", type=str, default="none",
        choices=["none", "4bit", "8bit"],
        help="Quantization to use when loading the model (default: none).",
    )
    parser.add_argument(
        "--datasets", nargs="*", default=None,
        help="Which datasets to evaluate, e.g. cti_mcq cybermetric seceval. "
             "Defaults to all datasets in the config.",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Directory to save evaluation results. "
             "Defaults to <experiment.output_dir>/baseline_eval.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=4,
        help="Batch size for generative inference (default: 4).",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=None,
        help="Max new tokens for generation. Defaults to config value.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Load config ──────────────────────────────────────────────────────
    cfg = load_config(
        config_path=args.config,
        project_root=str(_PROJECT_ROOT),
    )

    # ── Setup ────────────────────────────────────────────────────────────
    setup_logging(
        log_dir=cfg.experiment.logging_dir,
        experiment_name=cfg.experiment.name + "_eval_only",
    )
    set_seed(cfg.experiment.seed)

    logger = logging.getLogger(__name__)

    # ── Resolve model path ───────────────────────────────────────────────
    model_path = args.model_path or cfg.baseline_model_dir
    if not Path(model_path).exists():
        logger.error("Model path does not exist: %s", model_path)
        sys.exit(1)

    is_lora = args.is_lora
    quantization = args.quantization
    max_new_tokens = args.max_new_tokens or cfg.evaluation.max_new_tokens

    # ── Resolve output dir ───────────────────────────────────────────────
    output_dir = args.output_dir or str(
        Path(cfg.experiment.output_dir) / "baseline_eval"
    )

    logger.info("=" * 70)
    logger.info("EVALUATION ONLY PIPELINE")
    logger.info("  Model path   : %s", model_path)
    logger.info("  Is LoRA      : %s", is_lora)
    logger.info("  Quantization : %s", quantization)
    logger.info("  Max new tok  : %d", max_new_tokens)
    logger.info("  Output dir   : %s", output_dir)
    logger.info("  Datasets     : %s", args.datasets or cfg.evaluation.datasets)
    logger.info("=" * 70)

    # ── Build predictor ──────────────────────────────────────────────────
    predictor = CyberMCQPredictor(
        model_path=model_path,
        base_model_name=cfg.model.name,
        is_lora=is_lora,
        quantization=quantization,
        max_new_tokens=max_new_tokens,
    )

    # ── Run evaluation ───────────────────────────────────────────────────
    eval_results = evaluate_all_datasets(
        predictor=predictor,
        cfg=cfg,
        output_dir=output_dir,
        dataset_names=args.datasets,
    )

    # ── Summary ──────────────────────────────────────────────────────────
    logger.info("=" * 70)
    logger.info("EVALUATION COMPLETE")
    for name, res in eval_results.items():
        logger.info("  %-15s  accuracy = %.4f  (%d samples)",
                    name, res["accuracy"], res["num_samples"])
    logger.info("Results saved to: %s", output_dir)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
