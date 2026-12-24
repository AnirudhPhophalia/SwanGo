# D:\Payal Ma'am\SwanGo\src\data\dataset_loader.py

"""
Unified dataset loader for all three cybersecurity MCQ benchmarks.

Each loader normalises its source format into a common HuggingFace Dataset
with a standardised schema, then applies instruction formatting and tokenization.

Supported datasets
------------------
- CTI-MCQ     - tab-separated file with columns Question, Option A-D, GT
- CyberMetric - parquet with instruction, input, info, output
- SecEval     - JSON list of {question, choices, answer}
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
from datasets import Dataset, DatasetDict

logger = logging.getLogger(__name__)


# == Prompt templates ==========================================================

SYSTEM_PROMPT = (
    "You are a cybersecurity expert. Answer the following multiple-choice "
    "question by responding with only the letter of the correct option (A, B, C, or D)."
)

MCQ_TEMPLATE = (
    "Question: {question}\n\n"
    "Options:\n"
    "A) {option_a}\n"
    "B) {option_b}\n"
    "C) {option_c}\n"
    "D) {option_d}\n\n"
    "Answer:"
)


def build_instruction_prompt(
    question: str,
    option_a: str,
    option_b: str,
    option_c: str,
    option_d: str,
) -> str:
    """Build a plain instruction prompt (model-agnostic)."""
    user_content = MCQ_TEMPLATE.format(
        question=question,
        option_a=option_a,
        option_b=option_b,
        option_c=option_c,
        option_d=option_d,
    )
    return f"{SYSTEM_PROMPT}\n\n{user_content}"


def build_chat_messages(
    question: str,
    option_a: str,
    option_b: str,
    option_c: str,
    option_d: str,
) -> List[Dict[str, str]]:
    """Build chat-format messages for models with apply_chat_template."""
    user_content = MCQ_TEMPLATE.format(
        question=question,
        option_a=option_a,
        option_b=option_b,
        option_c=option_c,
        option_d=option_d,
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


# == Raw dataset loaders ======================================================

def load_cti_mcq(path: str) -> Dataset:
    """
    Load CTI-MCQ from a TSV file.

    Expected columns: Question, Option A, Option B, Option C, Option D, GT
    """
    path = str(path)
    logger.info("Loading CTI-MCQ from %s", path)
    df = pd.read_csv(path, sep="\t")

    required = {"Question", "Option A", "Option B", "Option C", "Option D", "GT"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CTI-MCQ file is missing columns: {missing}")

    records = []
    for _, row in df.iterrows():
        answer = str(row["GT"]).strip().upper()
        if answer not in {"A", "B", "C", "D"}:
            logger.warning("Skipping row with invalid GT=%r", row["GT"])
            continue
        records.append({
            "question": str(row["Question"]).strip(),
            "option_a": str(row["Option A"]).strip(),
            "option_b": str(row["Option B"]).strip(),
            "option_c": str(row["Option C"]).strip(),
            "option_d": str(row["Option D"]).strip(),
            "answer": answer,
            "source": "cti_mcq",
        })

    logger.info("CTI-MCQ: loaded %d samples", len(records))
    return Dataset.from_list(records)


def _parse_cybermetric_options(info_text: str) -> Dict[str, str]:
    """Parse the 'info' column which has lines like 'A: some text'."""
    options: Dict[str, str] = {}
    if not isinstance(info_text, str):
        return {"A": "", "B": "", "C": "", "D": ""}

    for line in info_text.split("\n"):
        line = line.strip()
        if not line:
            continue
        # Match patterns like "A: answer text" or "A) answer text"
        m = re.match(r"^([A-Da-d])\s*[:\)]\s*(.+)$", line)
        if m:
            options[m.group(1).upper()] = m.group(2).strip()

    return options


def _extract_gt_letter(output_text: str) -> str:
    """Extract the ground-truth letter from CyberMetric output field."""
    text = str(output_text).strip().upper()
    for letter in ["A", "B", "C", "D"]:
        if text.startswith(letter):
            return letter
    # Fallback: search for isolated letter
    m = re.search(r"\b([A-D])\b", text)
    if m:
        return m.group(1)
    return "X"


def load_cybermetric(path: str) -> Dataset:
    """
    Load CyberMetric from a parquet file.

    Expected columns: instruction, input, info, output
    """
    path = str(path)
    logger.info("Loading CyberMetric from %s", path)
    df = pd.read_parquet(path)

    records = []
    for _, row in df.iterrows():
        options = _parse_cybermetric_options(row.get("info", ""))
        answer = _extract_gt_letter(row.get("output", ""))

        # Build question from instruction + input
        question_parts = []
        if pd.notna(row.get("instruction")) and str(row["instruction"]).strip():
            question_parts.append(str(row["instruction"]).strip())
        if pd.notna(row.get("input")) and str(row["input"]).strip():
            question_parts.append(str(row["input"]).strip())
        question = " ".join(question_parts) if question_parts else ""

        if not question or answer == "X":
            continue

        records.append({
            "question": question,
            "option_a": options.get("A", ""),
            "option_b": options.get("B", ""),
            "option_c": options.get("C", ""),
            "option_d": options.get("D", ""),
            "answer": answer,
            "source": "cybermetric",
        })

    logger.info("CyberMetric: loaded %d samples", len(records))
    return Dataset.from_list(records)


def load_seceval(path: str) -> Dataset:
    """
    Load SecEval from a JSON file.

    Expected structure: list of {question, choices, answer}
    where choices is a list of strings like ["A: text", "B: text", ...]
    """
    path = str(path)
    logger.info("Loading SecEval from %s", path)

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = []
    for item in data:
        choices_raw = item.get("choices", [])
        options: Dict[str, str] = {}
        for c in choices_raw:
            c_str = str(c).strip()
            m = re.match(r"^([A-Da-d])\s*[:\)]\s*(.+)$", c_str)
            if m:
                options[m.group(1).upper()] = m.group(2).strip()

        answer = str(item.get("answer", "")).strip().upper()
        question = str(item.get("question", "")).strip()

        if answer not in {"A", "B", "C", "D"} or not question:
            continue

        records.append({
            "question": question,
            "option_a": options.get("A", ""),
            "option_b": options.get("B", ""),
            "option_c": options.get("C", ""),
            "option_d": options.get("D", ""),
            "answer": answer,
            "source": "seceval",
        })

    logger.info("SecEval: loaded %d samples", len(records))
    return Dataset.from_list(records)


# == Convenience dispatcher ====================================================

def load_dataset_by_name(name: str, path: str) -> Dataset:
    """Load a dataset by its canonical name."""
    loaders = {
        "cti_mcq": load_cti_mcq,
        "cybermetric": load_cybermetric,
        "seceval": load_seceval,
    }
    if name not in loaders:
        raise ValueError(f"Unknown dataset: {name!r}. Choose from {list(loaders)}")
    return loaders[name](path)


# == Formatting and tokenization ===============================================

def add_formatted_prompts(dataset: Dataset) -> Dataset:
    """
    Add a ``formatted_prompt`` column using the instruction template.
    """
    def _format(example: Dict[str, Any]) -> Dict[str, str]:
        prompt = build_instruction_prompt(
            question=example["question"],
            option_a=example["option_a"],
            option_b=example["option_b"],
            option_c=example["option_c"],
            option_d=example["option_d"],
        )
        return {"formatted_prompt": prompt}

    return dataset.map(_format, desc="Formatting prompts")


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: Any,
    max_length: int = 512,
    use_chat_template: bool = True,
) -> Dataset:
    """
    Tokenize a formatted dataset for causal LM training.

    - The prompt tokens are masked with -100 in labels so that loss is only
      computed on the answer token(s).
    - If the tokenizer has ``apply_chat_template`` and use_chat_template is True,
      it will be used for proper formatting.
    """

    def _tokenize(examples: Dict[str, Any]) -> Dict[str, Any]:
        all_input_ids = []
        all_attention_mask = []
        all_labels = []

        questions = examples["question"]
        opt_a = examples["option_a"]
        opt_b = examples["option_b"]
        opt_c = examples["option_c"]
        opt_d = examples["option_d"]
        answers = examples["answer"]

        for i in range(len(questions)):
            # Build prompt
            if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
                messages = build_chat_messages(
                    questions[i], opt_a[i], opt_b[i], opt_c[i], opt_d[i]
                )
                try:
                    prompt_text = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                except Exception:
                    prompt_text = build_instruction_prompt(
                        questions[i], opt_a[i], opt_b[i], opt_c[i], opt_d[i]
                    )
            else:
                prompt_text = build_instruction_prompt(
                    questions[i], opt_a[i], opt_b[i], opt_c[i], opt_d[i]
                )

            answer_text = " " + answers[i]
            full_text = prompt_text + answer_text

            # Tokenize full sequence
            full_tok = tokenizer(
                full_text,
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors=None,
            )

            # Tokenize prompt-only to find where answer starts
            prompt_tok = tokenizer(
                prompt_text,
                truncation=True,
                max_length=max_length,
                return_tensors=None,
            )
            prompt_len = len(prompt_tok["input_ids"])

            # Build labels: mask prompt tokens with -100
            labels = list(full_tok["input_ids"])
            labels[:prompt_len] = [-100] * prompt_len

            # Also mask padding tokens
            pad_token_id = tokenizer.pad_token_id
            if pad_token_id is not None:
                labels = [
                    -100 if tok_id == pad_token_id else lab
                    for tok_id, lab in zip(full_tok["input_ids"], labels)
                ]

            all_input_ids.append(full_tok["input_ids"])
            all_attention_mask.append(full_tok["attention_mask"])
            all_labels.append(labels)

        return {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_mask,
            "labels": all_labels,
        }

    tokenized = dataset.map(
        _tokenize,
        batched=True,
        batch_size=100,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )
    return tokenized


def prepare_train_val_split(
    dataset: Dataset,
    val_ratio: float = 0.15,
    seed: int = 42,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
) -> DatasetDict:
    """
    Split a Dataset into train/validation and optionally truncate for debugging.
    """
    splits = dataset.train_test_split(test_size=val_ratio, seed=seed)
    result = DatasetDict({
        "train": splits["train"],
        "validation": splits["test"],
    })

    if max_train is not None:
        result["train"] = result["train"].select(range(min(max_train, len(result["train"]))))
    if max_val is not None:
        result["validation"] = result["validation"].select(range(min(max_val, len(result["validation"]))))

    logger.info("Split sizes: train=%d, validation=%d",
                len(result["train"]), len(result["validation"]))
    return result


def get_combined_dataset_splits(
    cfg: Any,
    seed: int,
    train_ratio: float = 0.3,
) -> DatasetDict:
    """
    Load all three datasets (CTI-MCQ, CyberMetric, SecEval), split them individually 
    into train and test subsets based on the train_ratio, and concatenate them.
    
    Returns a unifying DatasetDict containing 'train' and 'test' combinations.
    """
    from datasets import concatenate_datasets
    
    cti_path = getattr(cfg.data, "cti_mcq_path", None)
    cyber_path = getattr(cfg.data, "cybermetric_path", getattr(cfg.data, "cybermetric_train_path", None))
    sec_path = getattr(cfg.data, "seceval_path", None)
    
    cti = load_cti_mcq(cti_path)
    cyber = load_cybermetric(cyber_path)
    sec = load_seceval(sec_path)
    
    test_size = 1.0 - train_ratio
    cti_splits = cti.train_test_split(test_size=test_size, seed=seed)
    cyber_splits = cyber.train_test_split(test_size=test_size, seed=seed)
    sec_splits = sec.train_test_split(test_size=test_size, seed=seed)
    
    train_merged = concatenate_datasets([cti_splits["train"], cyber_splits["train"], sec_splits["train"]])
    test_merged = concatenate_datasets([cti_splits["test"], cyber_splits["test"], sec_splits["test"]])
    
    # Shuffle the resulting datasets
    train_merged = train_merged.shuffle(seed=seed)
    test_merged = test_merged.shuffle(seed=seed)
    
    result = DatasetDict({
        "train": train_merged,
        "test": test_merged,
    })
    
    logger.info(
        "Combined split sizes (30/70): train=%d, test=%d",
        len(result["train"]), len(result["test"])
    )
    return result
