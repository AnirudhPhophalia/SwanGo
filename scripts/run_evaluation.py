#!/usr/bin/env python3
"""
Standalone evaluation pipeline.

Evaluate a previously trained model (baseline or LoRA) on any combination of
the three cybersecurity MCQ benchmarks.

Usage:
    python scripts/run_evaluation.py --model-path models/baseline --model-type baseline
    python scripts/run_evaluation.py --model-path models/lora_finetuned --model-type lora
    python scripts/run_evaluation.py --model-path models/lora_finetuned --model-type lora --datasets cti_mcq cybermetric
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import load_config
from src.evaluation.evaluator import evaluate_all_datasets
from src.inference.predictor import CyberMCQPredictor
from src.utils.logging_utils import setup_logging
from src.utils.reproducibility import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluation pipeline")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file")
    parser.add_argument("--model-path", type=str, required=True,
                        help="Path to the trained model directory")
    parser.add_argument("--model-type", type=str, choices=["baseline", "lora"],
                        default="lora", help="Type of model (baseline or lora)")
    parser.add_argument("--datasets", nargs="+",
                        default=None,
                        help="Datasets to evaluate on (default: all configured)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for results")
    parser.add_argument("--quantization", type=str, default=None,
                        help="Quantization for loading (none/4bit/8bit)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Batch size for inference")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load config
    cfg = load_config(
        config_path=args.config,
        project_root=str(_PROJECT_ROOT),
    )

    # Setup
    setup_logging(
        log_dir=cfg.experiment.logging_dir,
        experiment_name=cfg.experiment.name + "_eval",
    )
    set_seed(cfg.experiment.seed)

    import logging
    logger = logging.getLogger(__name__)

    # Determine quantization
    quantization = args.quantization
    if quantization is None:
        quantization = cfg.model.quantization if args.model_type == "lora" else "none"

    # Resolve model path
    model_path = args.model_path
    if not Path(model_path).is_absolute():
        model_path = str(_PROJECT_ROOT / model_path)

    # Output directory
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = str(Path(cfg.experiment.output_dir) / f"{args.model_type}_eval")

    logger.info("=" * 70)
    logger.info("EVALUATION PIPELINE")
    logger.info("Model path: %s", model_path)
    logger.info("Model type: %s", args.model_type)
    logger.info("Quantization: %s", quantization)
    logger.info("Output: %s", output_dir)
    logger.info("=" * 70)

    # Create predictor
    predictor = CyberMCQPredictor(
        model_path=model_path,
        base_model_name=cfg.model.name,
        is_lora=(args.model_type == "lora"),
        quantization=quantization,
        max_new_tokens=cfg.evaluation.max_new_tokens,
    )

    # Update batch size if specified
    if args.batch_size is not None:
        cfg.evaluation.batch_size = args.batch_size

    # Run evaluation
    dataset_names = args.datasets
    eval_results = evaluate_all_datasets(
        predictor=predictor,
        cfg=cfg,
        output_dir=output_dir,
        dataset_names=dataset_names,
    )

    # Print summary
    logger.info("=" * 70)
    logger.info("EVALUATION RESULTS SUMMARY")
    for name, res in eval_results.items():
        logger.info("  %-15s accuracy=%.4f  (%d samples)",
                    name, res["accuracy"], res["num_samples"])
    logger.info("Results saved to: %s", output_dir)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
