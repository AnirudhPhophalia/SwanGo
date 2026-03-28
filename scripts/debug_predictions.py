#!/usr/bin/env python3
"""
Quick debug script — runs a handful of samples through the saved model 
and prints the RAW generated text so you can see what it's outputting.

Usage:
    python scripts/debug_predictions.py
    python scripts/debug_predictions.py --model_path E:/slmCyber/models/baseline
    python scripts/debug_predictions.py --num_samples 20 --max_new_tokens 30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import load_config
from src.data.dataset_loader import (
    build_chat_messages,
    build_instruction_prompt,
    load_cti_mcq,
)
from src.inference.predictor import CyberMCQPredictor


def parse_args():
    parser = argparse.ArgumentParser(description="Debug model predictions")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to saved model (default: from config)")
    parser.add_argument("--num_samples", type=int, default=10,
                        help="Number of samples to run (default: 10)")
    parser.add_argument("--max_new_tokens", type=int, default=20,
                        help="Max tokens to generate (default: 20, use more to see full output)")
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = load_config(config_path=args.config, project_root=str(_PROJECT_ROOT))
    model_path = args.model_path or cfg.baseline_model_dir

    print(f"\n{'='*70}")
    print(f"DEBUG: Inspecting raw model outputs")
    print(f"  Model path: {model_path}")
    print(f"  Samples   : {args.num_samples}")
    print(f"  Max tokens: {args.max_new_tokens}")
    print(f"{'='*70}\n")

    # Load model and tokenizer directly
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.name, trust_remote_code=True
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()
    print(f"Model loaded on {model.device}\n")

    # Load a few samples from CTI-MCQ
    dataset = load_cti_mcq(cfg.data.cti_mcq_path)
    n = min(args.num_samples, len(dataset))

    for i in range(n):
        row = dataset[i]

        # Build prompt (chat template)
        messages = build_chat_messages(
            row["question"], row["option_a"], row["option_b"],
            row["option_c"], row["option_d"],
        )
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        except Exception:
            prompt = build_instruction_prompt(
                row["question"], row["option_a"], row["option_b"],
                row["option_c"], row["option_d"],
            )

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Decode only new tokens
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True)
        raw_output_with_special = tokenizer.decode(generated_ids, skip_special_tokens=False)

        # Also try extract_answer
        extracted = CyberMCQPredictor.extract_answer(raw_output)

        print(f"--- Sample {i+1}/{n} ---")
        print(f"  Question : {row['question'][:100]}...")
        print(f"  GT Answer: {row['answer']}")
        print(f"  Raw out  : {repr(raw_output)}")
        print(f"  Raw+spec : {repr(raw_output_with_special)}")
        print(f"  Token IDs: {generated_ids.tolist()}")
        print(f"  Extracted: {extracted}")
        print(f"  Correct? : {extracted == row['answer']}")
        print()

    print(f"{'='*70}")
    print("DONE. Check the Raw outputs above to understand what the model generates.")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
