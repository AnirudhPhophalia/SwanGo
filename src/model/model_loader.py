"""
Config-driven model loading with multi-model support and quantization fallback.

Supports:
- microsoft/phi-3-mini-4k-instruct  (default)
- Qwen/Qwen2.5-1.5B-Instruct
- google/gemma-2b-it
- Any other AutoModelForCausalLM-compatible model
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


# == Patch accelerate dispatch_model for quantized models ======================
# accelerate 1.13.x dispatch_model calls .to(device) on single-device models,
# which crashes with bitsandbytes 4-bit/8-bit quantization.  The model is
# already on the correct GPU, so we catch the error and continue.
# We must patch BOTH accelerate AND transformers.modeling_utils since 
# transformers does from accelerate import dispatch_model at import time.
try:
    import accelerate.big_modeling as _abm
    _original_dispatch_model = _abm.dispatch_model

    def _patched_dispatch_model(model, device_map, **kwargs):
        try:
            return _original_dispatch_model(model, device_map, **kwargs)
        except ValueError as exc:
            if "4-bit" in str(exc) or "8-bit" in str(exc):
                logger.debug("Skipped dispatch_model .to() for quantized model.")
                return model
            raise

    _abm.dispatch_model = _patched_dispatch_model

    # Also patch the reference inside transformers.modeling_utils
    import transformers.modeling_utils as _tmu
    if hasattr(_tmu, "dispatch_model"):
        _tmu.dispatch_model = _patched_dispatch_model
except Exception:
    pass  # accelerate not installed or API changed — ignore


# == Quantization helpers =====================================================

def _get_quantization_config(
    quantization: str,
    compute_dtype: torch.dtype,
):
    """
    Return a BitsAndBytesConfig for the requested quantization level,
    or None if quantization is disabled or bitsandbytes is unavailable.
    """
    if quantization == "none":
        return None

    try:
        from transformers import BitsAndBytesConfig
    except ImportError:
        logger.warning("BitsAndBytesConfig not available; falling back to no quantization.")
        return None

    try:
        import bitsandbytes  # noqa: F401  – just verify it's installed
    except ImportError:
        logger.warning(
            "bitsandbytes is not installed (common on Windows). "
            "Falling back to no quantization. Install with: pip install bitsandbytes"
        )
        return None

    if quantization == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    elif quantization == "8bit":
        return BitsAndBytesConfig(
            load_in_8bit=True,
        )
    else:
        logger.warning("Unknown quantization=%r, using none.", quantization)
        return None


def _resolve_dtype(dtype_str: str) -> torch.dtype:
    """Map a config string to a torch dtype."""
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(dtype_str.lower(), torch.float16)


# == Tokenizer ================================================================

def load_tokenizer(model_name: str, trust_remote_code: bool = True) -> Any:
    """
    Load tokenizer and ensure pad_token is set.

    Different models need different pad_token strategies:
    - Phi-3 / Qwen: use eos_token
    - Gemma: already has pad_token
    """
    logger.info("Loading tokenizer: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        logger.info("Set pad_token = eos_token (%r)", tokenizer.pad_token)

    # Ensure padding side is right for training
    tokenizer.padding_side = "right"

    return tokenizer


# == Model ====================================================================

def load_base_model(
    model_name: str,
    dtype: str = "bfloat16",
    quantization: str = "4bit",
    trust_remote_code: bool = True,
    use_gradient_checkpointing: bool = True,
    device_map: str = "auto",
) -> Any:
    """
    Load a pre-trained causal LM with optional quantization.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier.
    dtype : str
        Compute dtype string (float16, bfloat16, float32).
    quantization : str
        "none", "4bit", or "8bit".
    trust_remote_code : bool
        Whether to trust remote code (needed for Phi-3).
    use_gradient_checkpointing : bool
        Enable gradient checkpointing to trade compute for memory.
    device_map : str
        Device placement strategy.

    Returns
    -------
    model : PreTrainedModel
    """
    compute_dtype = _resolve_dtype(dtype)
    quant_config = _get_quantization_config(quantization, compute_dtype)

    logger.info(
        "Loading model: %s | dtype=%s | quantization=%s",
        model_name, dtype, quantization,
    )

    load_kwargs = {
        "pretrained_model_name_or_path": model_name,
        "trust_remote_code": trust_remote_code,
    }

    if quant_config is not None:
        load_kwargs["quantization_config"] = quant_config
        # Do NOT set device_map for quantized models — bitsandbytes handles
        # device placement internally. Setting device_map causes accelerate's
        # dispatch_model to call .to() which crashes with quantized models.
    else:
        load_kwargs["torch_dtype"] = compute_dtype
        load_kwargs["device_map"] = device_map

    model = AutoModelForCausalLM.from_pretrained(**load_kwargs)

    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled.")

    # Prepare model for k-bit training if quantized
    if quant_config is not None:
        try:
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model)
            logger.info("Model prepared for k-bit training.")
        except ImportError:
            logger.warning("peft not installed; skipping prepare_model_for_kbit_training.")

    # Log model size
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model loaded: %.2fM total params, %.2fM trainable",
        total_params / 1e6,
        trainable_params / 1e6,
    )

    return model


def load_model_and_tokenizer(
    model_name: str,
    dtype: str = "float16",
    quantization: str = "4bit",
    trust_remote_code: bool = True,
    use_gradient_checkpointing: bool = True,
) -> Tuple[Any, Any]:
    """Convenience: load both model and tokenizer."""
    tokenizer = load_tokenizer(model_name, trust_remote_code)
    model = load_base_model(
        model_name=model_name,
        dtype=dtype,
        quantization=quantization,
        trust_remote_code=trust_remote_code,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )
    return model, tokenizer
