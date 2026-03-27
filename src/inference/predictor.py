"""
Lazy-loaded, batched predictor for cybersecurity MCQ models.

Supports loading:
- Full base models
- LoRA-adapted models (via PeftModel)
- Merged models

Provides both single and batch prediction interfaces.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, List, Optional

import torch

logger = logging.getLogger(__name__)


class CyberMCQPredictor:
    """
    Predictor for cybersecurity multiple-choice questions.

    Lazily loads the model on first prediction. Supports both base models
    and LoRA-adapted models.

    Parameters
    ----------
    model_path : str
        Path to the saved model (or LoRA adapter directory).
    base_model_name : str
        HuggingFace model identifier for the base model.
    device : str, optional
        Device to run on ("cuda", "cpu", or "auto").
    is_lora : bool
        Whether model_path contains LoRA adapter weights.
    quantization : str
        Quantization setting ("none", "4bit", "8bit").
    max_new_tokens : int
        Maximum tokens to generate.
    """

    def __init__(
        self,
        model_path: str,
        base_model_name: str,
        device: Optional[str] = None,
        is_lora: bool = False,
        quantization: str = "none",
        max_new_tokens: int = 5,
        trust_remote_code: bool = True,
    ):
        self.model_path = model_path
        self.base_model_name = base_model_name
        self.is_lora = is_lora
        self.quantization = quantization
        self.max_new_tokens = max_new_tokens
        self.trust_remote_code = trust_remote_code

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = None
        self.tokenizer = None
        self._loaded = False

    def _load(self) -> None:
        """Lazily load model and tokenizer."""
        if self._loaded:
            return

        from src.model.model_loader import load_base_model, load_tokenizer

        logger.info("Loading tokenizer from %s", self.base_model_name)
        self.tokenizer = load_tokenizer(self.base_model_name, self.trust_remote_code)
        # Set left padding for generation
        self.tokenizer.padding_side = "left"

        if self.is_lora:
            # Load base model, then apply LoRA adapter
            logger.info("Loading base model + LoRA adapter from %s", self.model_path)
            base_model = load_base_model(
                model_name=self.base_model_name,
                quantization=self.quantization,
                trust_remote_code=self.trust_remote_code,
                use_gradient_checkpointing=False,
            )
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(base_model, self.model_path)
        else:
            # Load full model from model_path
            logger.info("Loading full model from %s", self.model_path)
            from transformers import AutoModelForCausalLM

            load_kwargs = {
                "pretrained_model_name_or_path": self.model_path,
                "trust_remote_code": self.trust_remote_code,
                "device_map": "auto" if self.device == "cuda" else None,
            }

            if self.quantization == "none":
                load_kwargs["torch_dtype"] = torch.float16
            else:
                from src.model.model_loader import _get_quantization_config, _resolve_dtype
                compute_dtype = _resolve_dtype("float16")
                qconfig = _get_quantization_config(self.quantization, compute_dtype)
                if qconfig:
                    load_kwargs["quantization_config"] = qconfig

            self.model = AutoModelForCausalLM.from_pretrained(**load_kwargs)

            if self.device != "cuda" or "device_map" not in load_kwargs:
                self.model = self.model.to(self.device)

        self.model.eval()
        self._loaded = True
        logger.info("Predictor ready on %s", self.device)

    @staticmethod
    def extract_answer(text: str) -> str:
        """
        Extract answer letter (A/B/C/D) from generated text.

        Uses multiple strategies:
        1. First character if it's A-D
        2. Regex search for isolated A-D
        3. Returns 'X' if no valid answer found
        """
        text = text.strip()
        if not text:
            return "X"

        # Strategy 1: first character
        first = text[0].upper()
        if first in {"A", "B", "C", "D"}:
            return first

        # Strategy 2: regex for patterns like "A)", "A.", "(A)", "Answer: A"
        patterns = [
            r"\b([A-D])\)",              # A)
            r"\b([A-D])\.",              # A.
            r"\(([A-D])\)",              # (A)
            r"answer\s*[:=]\s*([A-D])",  # Answer: A
            r"\b([A-D])\b",             # isolated A
        ]
        text_upper = text.upper()
        for pattern in patterns:
            m = re.search(pattern, text_upper, re.IGNORECASE)
            if m:
                return m.group(1).upper()

        return "X"

    def predict(self, prompt: str) -> str:
        """
        Generate a prediction for a single prompt.

        Returns the extracted answer letter (A/B/C/D or X for invalid).
        """
        self._load()

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=1.0,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        # Extract only new tokens
        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        decoded = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return self.extract_answer(decoded)

    def predict_batch(
        self,
        prompts: List[str],
        batch_size: int = 8,
        show_progress: bool = True,
    ) -> List[str]:
        """
        Generate predictions for multiple prompts with batching.

        Parameters
        ----------
        prompts : list[str]
            List of formatted prompts.
        batch_size : int
            Number of prompts per forward pass.
        show_progress : bool
            Whether to log progress.

        Returns
        -------
        list[str]
            Predicted answer letters.
        """
        self._load()

        predictions = []
        total = len(prompts)
        num_batches = (total + batch_size - 1) // batch_size

        for batch_idx in range(num_batches):
            start = batch_idx * batch_size
            end = min(start + batch_size, total)
            batch_prompts = prompts[start:end]

            # Tokenize batch with padding
            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            )
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    temperature=1.0,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            # Decode each sequence
            input_len = inputs["input_ids"].shape[1]
            for seq in outputs:
                generated_tokens = seq[input_len:]
                decoded = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                predictions.append(self.extract_answer(decoded))

            if show_progress and (batch_idx + 1) % 10 == 0:
                logger.info("Prediction progress: %d / %d batches", batch_idx + 1, num_batches)

        logger.info("Batch prediction complete: %d samples", total)
        return predictions
