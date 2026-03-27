"""
LoRA / QLoRA configuration factory.

Automatically selects the correct target modules per model architecture and
provides a single entry-point for applying PEFT adapters.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Union

from peft import LoraConfig, TaskType, get_peft_model

logger = logging.getLogger(__name__)


# == Per-model target modules ==================================================

# Maps (lowercased) model name fragments to their linear projection modules.
# This allows auto-detection of the right target modules based on the model name.
TARGET_MODULES_MAP: Dict[str, List[str]] = {
    "phi-3": ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
    "phi3": ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
    "qwen2": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "qwen": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "gemma": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "llama": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "mistral": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def _resolve_target_modules(
    model_name: str,
    target_modules: Union[str, List[str]],
) -> List[str]:
    """
    Resolve ``target_modules`` to a concrete list.

    If ``target_modules`` is ``"auto"``, look up the model name in
    ``TARGET_MODULES_MAP``.  Otherwise, use whatever was provided.
    """
    if isinstance(target_modules, list):
        return target_modules

    if target_modules == "auto":
        model_lower = model_name.lower()
        for key, modules in TARGET_MODULES_MAP.items():
            if key in model_lower:
                logger.info("Auto-detected target modules for %r: %s", key, modules)
                return modules

        # Fallback: common projection names found in most transformer models
        default = ["q_proj", "v_proj"]
        logger.warning(
            "Could not auto-detect target modules for %r. "
            "Falling back to %s. Consider specifying lora.target_modules explicitly.",
            model_name, default,
        )
        return default

    raise ValueError(f"Invalid target_modules value: {target_modules!r}")


# == Public API ================================================================

def get_lora_config(
    model_name: str,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    task_type: str = "CAUSAL_LM",
    bias: str = "none",
    target_modules: Union[str, List[str]] = "auto",
) -> LoraConfig:
    """
    Create a ``LoraConfig`` with model-appropriate target modules.

    Parameters
    ----------
    model_name : str
        HuggingFace model name (used for auto-detection).
    r : int
        LoRA rank.
    alpha : int
        LoRA alpha (scaling).
    dropout : float
        LoRA dropout.
    task_type : str
        PEFT task type, usually "CAUSAL_LM".
    bias : str
        Bias handling: "none", "all", or "lora_only".
    target_modules : str | list[str]
        "auto" for auto-detection, or explicit list.
    """
    resolved_modules = _resolve_target_modules(model_name, target_modules)

    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=resolved_modules,
        lora_dropout=dropout,
        bias=bias,
        task_type=getattr(TaskType, task_type, TaskType.CAUSAL_LM),
    )

    logger.info(
        "LoRA config: r=%d, alpha=%d, dropout=%.2f, modules=%s",
        r, alpha, dropout, resolved_modules,
    )
    return config


def apply_lora(model: Any, lora_config: LoraConfig) -> Any:
    """
    Wrap a model with LoRA adapters and log the trainable parameter count.

    Returns the PEFT-wrapped model.
    """
    peft_model = get_peft_model(model, lora_config)

    # Log trainable vs total params
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())
    pct = 100 * trainable / total if total > 0 else 0

    logger.info(
        "LoRA applied: trainable=%s (%.2f%% of %s total)",
        f"{trainable:,}", pct, f"{total:,}",
    )
    peft_model.print_trainable_parameters()

    return peft_model
