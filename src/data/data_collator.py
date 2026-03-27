"""
Custom data collator for causal-LM MCQ training.

Handles dynamic padding (more memory-efficient than max_length padding)
and proper label masking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch


@dataclass
class DataCollatorForMCQ:
    """
    Data collator that pads input_ids, attention_mask, and labels to the
    longest sequence in the batch (dynamic padding).

    Labels are padded with -100 so that the loss function ignores them.

    Parameters
    ----------
    tokenizer : Any
        A HuggingFace tokenizer (used to get ``pad_token_id``).
    max_length : int, optional
        Hard upper limit on sequence length.  ``None`` means no limit beyond
        what was set during tokenization.
    padding_side : str
        ``"right"`` (default, used during training) or ``"left"`` (generation).
    """

    tokenizer: Any
    max_length: Optional[int] = None
    padding_side: str = "right"

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Determine pad token id
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        # Find max length in this batch
        batch_max = max(len(f["input_ids"]) for f in features)
        if self.max_length is not None:
            batch_max = min(batch_max, self.max_length)

        input_ids_batch = []
        attention_mask_batch = []
        labels_batch = []

        for f in features:
            ids = list(f["input_ids"])[:batch_max]
            mask = list(f["attention_mask"])[:batch_max]
            labs = list(f["labels"])[:batch_max] if "labels" in f else list(ids)

            pad_len = batch_max - len(ids)

            if self.padding_side == "right":
                ids = ids + [pad_id] * pad_len
                mask = mask + [0] * pad_len
                labs = labs + [-100] * pad_len
            else:
                ids = [pad_id] * pad_len + ids
                mask = [0] * pad_len + mask
                labs = [-100] * pad_len + labs

            input_ids_batch.append(ids)
            attention_mask_batch.append(mask)
            labels_batch.append(labs)

        return {
            "input_ids": torch.tensor(input_ids_batch, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask_batch, dtype=torch.long),
            "labels": torch.tensor(labels_batch, dtype=torch.long),
        }
