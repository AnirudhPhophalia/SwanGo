"""
Custom training callbacks for structured metrics logging.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

logger = logging.getLogger(__name__)


class MetricsLoggingCallback(TrainerCallback):
    """
    Logs training and evaluation metrics in a structured format.

    Tracks:
    - Per-step training loss and learning rate
    - Per-epoch evaluation metrics
    - GPU memory usage
    - Training speed (samples/sec)
    """

    def __init__(self):
        super().__init__()
        self._start_time: Optional[float] = None
        self._step_losses: list = []

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self._start_time = time.time()
        logger.info("Training started at step %d", state.global_step)

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: Optional[Dict[str, float]] = None,
        **kwargs: Any,
    ) -> None:
        if logs is None:
            return

        step = state.global_step
        epoch = state.epoch or 0

        # Log GPU memory if available
        gpu_mem = ""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            gpu_mem = f" | GPU: {allocated:.1f}GB alloc / {reserved:.1f}GB reserved"

        # Format log line
        parts = [f"Step {step}"]
        if "loss" in logs:
            parts.append(f"loss={logs['loss']:.4f}")
            self._step_losses.append(logs["loss"])
        if "learning_rate" in logs:
            parts.append(f"lr={logs['learning_rate']:.2e}")
        if "eval_loss" in logs:
            parts.append(f"eval_loss={logs['eval_loss']:.4f}")
        if "eval_accuracy" in logs:
            parts.append(f"eval_acc={logs['eval_accuracy']:.4f}")

        parts.append(f"epoch={epoch:.2f}")

        logger.info(" | ".join(parts) + gpu_mem)

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: Optional[Dict[str, float]] = None,
        **kwargs: Any,
    ) -> None:
        if metrics:
            logger.info(
                "EVAL @ step %d: %s",
                state.global_step,
                " | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in metrics.items()),
            )

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        elapsed = time.time() - self._start_time if self._start_time else 0
        logger.info(
            "Training completed in %.1f minutes (%d steps, %.1f steps/min)",
            elapsed / 60,
            state.global_step,
            state.global_step / (elapsed / 60) if elapsed > 0 else 0,
        )

        if self._step_losses:
            logger.info(
                "Loss summary: start=%.4f, end=%.4f, min=%.4f",
                self._step_losses[0],
                self._step_losses[-1],
                min(self._step_losses),
            )

            # Save loss curve data
            loss_path = Path(args.output_dir) / "loss_curve.json"
            loss_path.parent.mkdir(parents=True, exist_ok=True)
            with open(loss_path, "w") as f:
                json.dump(self._step_losses, f)
