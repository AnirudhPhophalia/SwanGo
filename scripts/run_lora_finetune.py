#!/usr/bin/env python3
"""
LoRA / QLoRA fine-tuning pipeline.

Usage:
    python scripts/run_lora_finetune.py
    python scripts/run_lora_finetune.py --config configs/default.yaml
    python scripts/run_lora_finetune.py --overrides lora__r=32 training__num_epochs=8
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
    get_combined_dataset_splits,
    tokenize_dataset,
)
from src.evaluation.evaluator import evaluate_all_datasets
from src.inference.predictor import CyberMCQPredictor
from src.model.lora_config import apply_lora, get_lora_config
from src.model.model_loader import load_model_and_tokenizer
from src.training.trainer import run_training
from src.utils.logging_utils import setup_logging
from src.utils.reproducibility import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning pipeline")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file")
    parser.add_argument("--merge-and-save", action="store_true",
                        help="Merge LoRA weights into base model after training")
    parser.add_argument("--overrides", nargs="*", default=[],
                        help="Key=value overrides, e.g. lora__r=32")
    return parser.parse_args()


def main():
    args = parse_args()

    # Parse overrides
    overrides = {}
    for ov in args.overrides:
        if "=" in ov:
            k, v = ov.split("=", 1)
            try:
                v = int(v)
            except ValueError:
                try:
                    v = float(v)
                except ValueError:
                    pass
            overrides[k] = v

    # Load config
    cfg = load_config(
        config_path=args.config,
        project_root=str(_PROJECT_ROOT),
        **overrides,
    )

    # Setup
    setup_logging(
        log_dir=cfg.experiment.logging_dir,
        experiment_name=cfg.experiment.name + "_lora",
    )
    set_seed(cfg.experiment.seed)

    import logging
    logger = logging.getLogger(__name__)
    logger.info("=" * 70)
    logger.info("LoRA FINE-TUNING PIPELINE")
    logger.info("Model: %s", cfg.model.name)
    logger.info("LoRA config: r=%d, alpha=%d, dropout=%.2f",
                cfg.lora.r, cfg.lora.alpha, cfg.lora.dropout)
    logger.info("Quantization: %s", cfg.model.quantization)
    logger.info("=" * 70)

    # ── Step 1: Load and preprocess dataset ──────────────────────────────
    logger.info("Step 1: Loading multiple datasets (CTI-MCQ, CyberMetric, SecEval)...")

    from datasets import DatasetDict

    # Load uniformly split datasets
    train_ratio = getattr(cfg.data, "train_fraction", 0.3)
    raw_splits = get_combined_dataset_splits(
        cfg=cfg,
        seed=cfg.experiment.seed,
        train_ratio=train_ratio,
    )

    # Format prompts
    raw_splits["train"] = add_formatted_prompts(raw_splits["train"])
    raw_splits["test"] = add_formatted_prompts(raw_splits["test"])

    logger.info(f"Final merged dataset size: train={len(raw_splits['train'])}, test={len(raw_splits['test'])}")


    # ── Step 2: Load model with quantization + LoRA ──────────────────────
    logger.info("Step 2: Loading model with quantization + LoRA...")
    model, tokenizer = load_model_and_tokenizer(
        model_name=cfg.model.name,
        dtype=cfg.model.dtype,
        quantization=cfg.model.quantization,
        trust_remote_code=cfg.model.trust_remote_code,
        use_gradient_checkpointing=cfg.model.use_gradient_checkpointing,
    )

    # Apply LoRA
    lora_config = get_lora_config(
        model_name=cfg.model.name,
        r=cfg.lora.r,
        alpha=cfg.lora.alpha,
        dropout=cfg.lora.dropout,
        task_type=cfg.lora.task_type,
        bias=cfg.lora.bias,
        target_modules=cfg.lora.target_modules,
    )
    model = apply_lora(model, lora_config)

    # ── Step 3: Tokenize and split ───────────────────────────────────────
    logger.info("Step 3: Tokenizing and readying splits...")
    
    train_tokenized = tokenize_dataset(
        raw_splits["train"], tokenizer,
        max_length=cfg.model.max_seq_length,
        use_chat_template=True,
    )
    test_tokenized = tokenize_dataset(
        raw_splits["test"], tokenizer,
        max_length=cfg.model.max_seq_length,
        use_chat_template=True,
    )

    if cfg.data.max_train_samples:
        train_tokenized = train_tokenized.select(range(min(cfg.data.max_train_samples, len(train_tokenized))))
    if cfg.data.max_eval_samples:
        test_tokenized = test_tokenized.select(range(min(cfg.data.max_eval_samples, len(test_tokenized))))

    splits = DatasetDict({
        "train": train_tokenized,
        "validation": test_tokenized,
    })

    # ── Step 4: Train ────────────────────────────────────────────────────
    output_dir = cfg.lora_model_dir
    logger.info("Step 4: Training (output: %s)...", output_dir)

    results = run_training(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        train_val_dataset=splits,
        output_dir=output_dir,
        is_lora=True,
    )

    # ── Step 4b: Optionally merge LoRA into base model ───────────────────
    if args.merge_and_save:
        logger.info("Merging LoRA weights into base model...")
        merged_model = model.merge_and_unload()
        merged_dir = str(Path(output_dir).parent / "lora_merged")
        Path(merged_dir).mkdir(parents=True, exist_ok=True)
        merged_model.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        logger.info("Merged model saved to %s", merged_dir)

    # ── Step 5: Evaluate on all datasets ─────────────────────────────────
    logger.info("Step 5: Cross-dataset evaluation...")
    eval_output = str(Path(cfg.experiment.output_dir) / "lora_eval")

    predictor = CyberMCQPredictor(
        model_path=output_dir,
        base_model_name=cfg.model.name,
        is_lora=True,
        quantization=cfg.model.quantization,
        max_new_tokens=cfg.evaluation.max_new_tokens,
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
        output_dir=eval_output,
        datasets_dict=eval_datasets_dict,
    )

    logger.info("=" * 70)
    logger.info("LoRA FINE-TUNING COMPLETE")
    for name, res in eval_results.items():
        logger.info("  %s: accuracy=%.4f", name, res["accuracy"])
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
