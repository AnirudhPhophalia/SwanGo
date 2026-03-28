#!/usr/bin/env python3
"""
End-to-end baseline (full fine-tuning) training pipeline.

Usage:
    python scripts/run_baseline.py
    python scripts/run_baseline.py --config configs/baseline.yaml
    python scripts/run_baseline.py --config configs/baseline.yaml --training__num_epochs 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import load_config
from src.data.dataset_loader import (
    add_formatted_prompts,
    load_cti_mcq,
    prepare_train_val_split,
    tokenize_dataset,
)
from src.evaluation.evaluator import evaluate_all_datasets
from src.inference.predictor import CyberMCQPredictor
from src.model.model_loader import load_model_and_tokenizer
from src.training.trainer import run_training
from src.utils.logging_utils import setup_logging
from src.utils.reproducibility import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Baseline training pipeline")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file (default: configs/baseline.yaml)")
    # Allow arbitrary overrides
    parser.add_argument("--overrides", nargs="*", default=[],
                        help="Key=value overrides, e.g. training__num_epochs=3")
    return parser.parse_args()


def main():
    args = parse_args()

    # Parse overrides
    overrides = {}
    for ov in args.overrides:
        if "=" in ov:
            k, v = ov.split("=", 1)
            # Try to parse numeric values
            try:
                v = int(v)
            except ValueError:
                try:
                    v = float(v)
                except ValueError:
                    pass
            overrides[k] = v

    # Load config — default to baseline.yaml (has lower LR for full fine-tuning)
    config_path = args.config
    if config_path is None:
        baseline_cfg = _PROJECT_ROOT / "configs" / "baseline.yaml"
        if baseline_cfg.exists():
            config_path = str(baseline_cfg)

    cfg = load_config(
        config_path=config_path,
        project_root=str(_PROJECT_ROOT),
        **overrides,
    )

    # Setup
    setup_logging(
        log_dir=cfg.experiment.logging_dir,
        experiment_name=cfg.experiment.name + "_baseline",
    )
    set_seed(cfg.experiment.seed)

    import logging
    logger = logging.getLogger(__name__)
    logger.info("=" * 70)
    logger.info("BASELINE TRAINING PIPELINE")
    logger.info("Model: %s", cfg.model.name)
    logger.info("Config: %s", args.config or "default")
    logger.info("=" * 70)

    # ── Step 1: Load and preprocess dataset ──────────────────────────────
    logger.info("Step 1: Loading CTI-MCQ dataset...")
    dataset = load_cti_mcq(cfg.data.cti_mcq_path)
    dataset = add_formatted_prompts(dataset)

    # ── Step 2: Load model and tokenizer ─────────────────────────────────
    logger.info("Step 2: Loading model and tokenizer...")

    # For baseline, we train without LoRA so disable quantization
    # (full fine-tuning on quantized models is not well-supported)
    model, tokenizer = load_model_and_tokenizer(
        model_name=cfg.model.name,
        dtype=cfg.model.dtype,
        quantization="none",  # Full fine-tuning needs full precision
        trust_remote_code=cfg.model.trust_remote_code,
        use_gradient_checkpointing=cfg.model.use_gradient_checkpointing,
    )

    # ── Step 3: Tokenize and split ───────────────────────────────────────
    logger.info("Step 3: Tokenizing and splitting...")
    tokenized = tokenize_dataset(
        dataset, tokenizer,
        max_length=cfg.model.max_seq_length,
        use_chat_template=True,
    )

    splits = prepare_train_val_split(
        tokenized,
        val_ratio=cfg.data.val_split_ratio,
        seed=cfg.experiment.seed,
        max_train=cfg.data.max_train_samples,
        max_val=cfg.data.max_eval_samples,
    )

    # ── Step 4: Train ────────────────────────────────────────────────────
    output_dir = cfg.baseline_model_dir
    logger.info("Step 4: Training (output: %s)...", output_dir)

    results = run_training(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        train_val_dataset=splits,
        output_dir=output_dir,
        is_lora=False,
    )

    # ── Step 5: Evaluate on all datasets ─────────────────────────────────
    # Free training model from GPU to avoid OOM during evaluation
    logger.info("Step 5: Freeing training model and preparing for evaluation...")
    import gc
    del model
    del results
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass

    logger.info("Step 5: Cross-dataset evaluation (generative)...")
    eval_output = str(Path(cfg.experiment.output_dir) / "baseline_eval")

    # Use the generative predictor (memory-efficient, no logit accumulation)
    predictor = CyberMCQPredictor(
        model_path=output_dir,
        base_model_name=cfg.model.name,
        is_lora=False,
        quantization="none",
        max_new_tokens=cfg.evaluation.max_new_tokens,
    )

    eval_results = evaluate_all_datasets(
        predictor=predictor,
        cfg=cfg,
        output_dir=eval_output,
    )

    logger.info("=" * 70)
    logger.info("BASELINE TRAINING COMPLETE")
    for name, res in eval_results.items():
        logger.info("  %s: accuracy=%.4f", name, res["accuracy"])
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
