"""
Full training pipeline with evaluation, checkpointing, and experiment tracking.

Supports two modes:
1. Baseline full fine-tuning
2. LoRA / QLoRA parameter-efficient fine-tuning

Both use HuggingFace Trainer with:
- Gradient accumulation
- Cosine LR scheduling with warmup
- Mixed precision (fp16)
- Evaluation at each epoch
- Best-model checkpointing
- TensorBoard logging
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from datasets import DatasetDict
from transformers import (
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.config import PipelineConfig
from src.data.data_collator import DataCollatorForMCQ
from src.training.callbacks import MetricsLoggingCallback

logger = logging.getLogger(__name__)


# == Metrics computation for Trainer ===========================================

def _compute_metrics_factory(tokenizer: Any):
    """
    Return a ``compute_metrics`` callable compatible with HuggingFace Trainer.

    For causal LM, eval_prediction contains logits and labels. We extract the
    predicted token at each label position and check if it matches the
    ground truth answer (A/B/C/D).
    """
    # Answer token IDs for fast comparison
    answer_tokens = {}
    for letter in ["A", "B", "C", "D"]:
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if ids:
            answer_tokens[ids[0]] = letter
        # Also try with space prefix
        ids_space = tokenizer.encode(" " + letter, add_special_tokens=False)
        if ids_space:
            answer_tokens[ids_space[-1]] = letter

    def compute_metrics(eval_pred) -> Dict[str, float]:
        logits, labels = eval_pred

        if isinstance(logits, tuple):
            logits = logits[0]

        # Convert to numpy if tensor
        if hasattr(logits, "numpy"):
            logits = logits.numpy()
        if hasattr(labels, "numpy"):
            labels = labels.numpy()

        correct = 0
        total = 0

        for i in range(len(labels)):
            # Find positions where labels != -100 (answer tokens)
            label_positions = np.where(labels[i] != -100)[0]
            if len(label_positions) == 0:
                continue

            # Use the first answer token position
            pos = label_positions[0]
            if pos >= logits.shape[1]:
                continue

            # logits may be pre-processed (argmax'd → 2D) or raw (3D)
            if logits.ndim == 3:
                predicted_id = int(np.argmax(logits[i, pos]))
            else:
                predicted_id = int(logits[i, pos])
            true_id = int(labels[i, pos])

            # Check if predicted matches true
            pred_letter = answer_tokens.get(predicted_id, "X")
            true_letter = answer_tokens.get(true_id, "X")

            if pred_letter == true_letter and pred_letter != "X":
                correct += 1
            total += 1

        accuracy = correct / total if total > 0 else 0.0
        return {"accuracy": accuracy, "eval_samples": total}

    return compute_metrics


# == Training entry-point =====================================================

def run_training(
    cfg: PipelineConfig,
    model: Any,
    tokenizer: Any,
    train_val_dataset: DatasetDict,
    output_dir: str,
    is_lora: bool = False,
) -> Dict[str, Any]:
    """
    Run the training loop.

    Parameters
    ----------
    cfg : PipelineConfig
        Full pipeline configuration.
    model : PreTrainedModel
        Model to train (optionally wrapped with LoRA).
    tokenizer : PreTrainedTokenizer
        Tokenizer matching the model.
    train_val_dataset : DatasetDict
        Must contain "train" and "validation" splits.
    output_dir : str
        Directory to save checkpoints and final model.
    is_lora : bool
        If True, only save adapter weights (not the full model).

    Returns
    -------
    dict
        Training results including final metrics.
    """
    tc = cfg.training
    ec = cfg.experiment

    # Resolve logging dir
    logging_dir = str(Path(ec.logging_dir) / ec.name)

    # Data collator
    data_collator = DataCollatorForMCQ(tokenizer=tokenizer, max_length=cfg.model.max_seq_length)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=tc.num_epochs,
        per_device_train_batch_size=tc.per_device_batch_size,
        per_device_eval_batch_size=tc.per_device_batch_size,
        gradient_accumulation_steps=tc.gradient_accumulation_steps,
        learning_rate=tc.learning_rate,
        weight_decay=tc.weight_decay,
        warmup_ratio=tc.warmup_ratio,
        lr_scheduler_type=tc.lr_scheduler_type,
        fp16=tc.fp16,
        bf16=tc.bf16,
        max_grad_norm=tc.max_grad_norm,
        optim=tc.optim,
        logging_steps=tc.logging_steps,
        logging_dir=logging_dir,
        eval_strategy=tc.eval_strategy,
        eval_steps=tc.eval_steps,
        save_strategy=tc.save_strategy,
        save_total_limit=tc.save_total_limit,
        load_best_model_at_end=tc.load_best_model_at_end,
        metric_for_best_model=tc.metric_for_best_model,
        greater_is_better=tc.greater_is_better,
        report_to=tc.report_to,
        dataloader_num_workers=tc.dataloader_num_workers,
        remove_unused_columns=tc.remove_unused_columns,
        seed=ec.seed,
        data_seed=ec.seed,
    )

    # Compute metrics function
    compute_metrics_fn = _compute_metrics_factory(tokenizer)

    # Callbacks
    callbacks = [MetricsLoggingCallback()]
    if tc.load_best_model_at_end:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=3))

    # Build Trainer
    # preprocess_logits_for_metrics: keep only argmax token IDs instead of
    # full logit tensors (vocab_size × seq_len). Without this, evaluation
    # accumulates ~30+ GB of logits and OOMs on 16GB GPUs.
    def _preprocess_logits(logits, labels):
        return logits.argmax(dim=-1)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_val_dataset["train"],
        eval_dataset=train_val_dataset["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
        preprocess_logits_for_metrics=_preprocess_logits,
        callbacks=callbacks,
    )

    # Train
    logger.info("=" * 60)
    logger.info("STARTING TRAINING")
    logger.info("  Mode: %s", "LoRA" if is_lora else "Baseline")
    logger.info("  Model: %s", cfg.model.name)
    logger.info("  Epochs: %d", tc.num_epochs)
    logger.info("  Batch size: %d x %d GPUs x %d accum = %d effective",
                tc.per_device_batch_size, max(1, torch.cuda.device_count()),
                tc.gradient_accumulation_steps,
                tc.per_device_batch_size * max(1, torch.cuda.device_count()) * tc.gradient_accumulation_steps)
    logger.info("  Learning rate: %s", tc.learning_rate)
    logger.info("  Output: %s", output_dir)
    logger.info("=" * 60)

    train_result = trainer.train()

    # Save model
    logger.info("Saving model to %s", output_dir)
    if is_lora:
        # Save only adapter weights
        model.save_pretrained(output_dir)
    else:
        trainer.save_model(output_dir)

    tokenizer.save_pretrained(output_dir)

    # Save training metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    # NOTE: Final evaluation is NOT done here because Trainer.evaluate()
    # accumulates all logits in GPU memory, causing OOM on 16GB GPUs.
    # Use the generative predictor (CyberMCQPredictor) for evaluation instead.
    # See run_baseline.py Step 5 or run_eval_only.py.

    # Save results summary
    results = {
        "train_metrics": metrics,
        "model_name": cfg.model.name,
        "is_lora": is_lora,
        "output_dir": output_dir,
    }

    results_path = Path(output_dir) / "training_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info("Training complete. Results saved to %s", results_path)
    return results
