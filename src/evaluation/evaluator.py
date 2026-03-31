"""
Unified evaluator for all cybersecurity MCQ benchmarks.

Runs generative inference on each dataset, extracts answer letters, and
computes comprehensive metrics (accuracy, confusion matrix, per-class
precision/recall/F1, prediction distribution).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
from datasets import Dataset

from src.config import PipelineConfig
from src.data.dataset_loader import (
    add_formatted_prompts,
    build_chat_messages,
    build_instruction_prompt,
    load_dataset_by_name,
)
from src.inference.predictor import CyberMCQPredictor
from src.utils.metrics import (
    compute_accuracy,
    compute_classification_report,
    compute_confusion_matrix,
    compute_prediction_distribution,
    plot_accuracy_comparison,
    plot_confusion_matrix,
)

logger = logging.getLogger(__name__)


# == Single-dataset evaluation ================================================

def evaluate_dataset(
    predictor: CyberMCQPredictor,
    dataset: Dataset,
    dataset_name: str,
    output_dir: str,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluate a model on a single dataset.

    Parameters
    ----------
    predictor : CyberMCQPredictor
        Initialized predictor with loaded model.
    dataset : Dataset
        Dataset with standardised schema (question, option_a..d, answer, source).
    dataset_name : str
        Name for logging and file output.
    output_dir : str
        Directory to save results.
    max_samples : int, optional
        Cap the number of samples for faster evaluation.

    Returns
    -------
    dict
        Evaluation results including accuracy, confusion matrix, classification report.
    """
    if max_samples is not None and max_samples < len(dataset):
        dataset = dataset.select(range(max_samples))

    logger.info("Evaluating on %s (%d samples)...", dataset_name, len(dataset))

    # Build prompts
    prompts = []
    ground_truth = []

    for i in range(len(dataset)):
        row = dataset[i]

        # Try chat template first, fall back to plain prompt
        if predictor.tokenizer is not None and hasattr(predictor.tokenizer, "apply_chat_template"):
            messages = build_chat_messages(
                row["question"], row["option_a"], row["option_b"],
                row["option_c"], row["option_d"],
            )
            try:
                prompt = predictor.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
            except Exception:
                prompt = build_instruction_prompt(
                    row["question"], row["option_a"], row["option_b"],
                    row["option_c"], row["option_d"],
                )
        else:
            prompt = build_instruction_prompt(
                row["question"], row["option_a"], row["option_b"],
                row["option_c"], row["option_d"],
            )

        prompts.append(prompt)
        ground_truth.append(row["answer"])

    # Run batched prediction
    predictions = predictor.predict_batch(prompts)

    # Compute metrics
    accuracy = compute_accuracy(predictions, ground_truth)
    cm = compute_confusion_matrix(predictions, ground_truth)
    report = compute_classification_report(predictions, ground_truth)
    distribution = compute_prediction_distribution(predictions)

    # Log results
    logger.info("=" * 50)
    logger.info("RESULTS for %s", dataset_name)
    logger.info("  Accuracy: %.4f (%d / %d)", accuracy,
                sum(1 for p, g in zip(predictions, ground_truth) if p == g),
                len(ground_truth))
    logger.info("  Prediction distribution: %s", distribution)
    logger.info("  Per-class report:")
    for label in ["A", "B", "C", "D"]:
        if label in report:
            r = report[label]
            logger.info("    %s: P=%.3f R=%.3f F1=%.3f (n=%d)",
                        label, r["precision"], r["recall"], r["f1"], r["support"])
    logger.info("  Macro avg: P=%.3f R=%.3f F1=%.3f",
                report["macro_avg"]["precision"],
                report["macro_avg"]["recall"],
                report["macro_avg"]["f1"])
    logger.info("=" * 50)

    # Save results
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Predictions CSV
    pred_df = pd.DataFrame({
        "question": [dataset[i]["question"] for i in range(len(dataset))],
        "ground_truth": ground_truth,
        "prediction": predictions,
        "correct": [p == g for p, g in zip(predictions, ground_truth)],
    })
    pred_df.to_csv(out_path / f"{dataset_name}_predictions.csv", index=False)

    # 2. Confusion matrix plot
    plot_confusion_matrix(
        cm,
        title=f"Confusion Matrix - {dataset_name}",
        save_path=str(out_path / f"{dataset_name}_confusion_matrix.png"),
    )

    # 3. JSON results
    results = {
        "dataset": dataset_name,
        "num_samples": len(dataset),
        "accuracy": accuracy,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "prediction_distribution": distribution,
    }

    with open(out_path / f"{dataset_name}_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    return results


# == Multi-dataset evaluation =================================================

def evaluate_all_datasets(
    predictor: CyberMCQPredictor,
    cfg: PipelineConfig,
    output_dir: str,
    dataset_names: Optional[List[str]] = None,
    datasets_dict: Optional[Dict[str, Dataset]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluate the model on all configured datasets and produce comparison plots.

    Parameters
    ----------
    predictor : CyberMCQPredictor
        Initialized predictor.
    cfg : PipelineConfig
        Configuration with dataset paths.
    output_dir : str
        Top-level output directory.
    dataset_names : list[str], optional
        Which datasets to evaluate. Defaults to cfg.evaluation.datasets.

    Returns
    -------
    dict
        Mapping {dataset_name: results_dict}.
    """
    all_results: Dict[str, Dict[str, Any]] = {}

    if datasets_dict is not None:
        for name, dataset in datasets_dict.items():
            try:
                results = evaluate_dataset(
                    predictor=predictor,
                    dataset=dataset,
                    dataset_name=name,
                    output_dir=output_dir,
                    max_samples=cfg.data.max_eval_samples,
                )
                all_results[name] = results
            except Exception as e:
                logger.error("Failed to evaluate %s: %s", name, e, exc_info=True)
    else:
        if dataset_names is None:
            dataset_names = cfg.evaluation.datasets

        # Map dataset names to their paths
        path_map = {
            "cti_mcq": cfg.data.cti_mcq_path,
            "cybermetric": getattr(cfg.data, "cybermetric_path", getattr(cfg.data, "cybermetric_train_path", None)),
            "seceval": cfg.data.seceval_path,
        }

        for name in dataset_names:
            path = path_map.get(name)
            if path is None:
                logger.warning("No path configured for dataset %r, skipping.", name)
                continue

            if not Path(path).exists():
                logger.warning("Dataset file not found: %s, skipping %s.", path, name)
                continue

            try:
                dataset = load_dataset_by_name(name, path)
                results = evaluate_dataset(
                    predictor=predictor,
                    dataset=dataset,
                    dataset_name=name,
                    output_dir=output_dir,
                    max_samples=cfg.data.max_eval_samples,
                )
                all_results[name] = results
            except Exception as e:
                logger.error("Failed to evaluate %s: %s", name, e, exc_info=True)

    # Comparison plot
    if len(all_results) > 1:
        names = list(all_results.keys())
        accs = [all_results[n]["accuracy"] for n in names]
        plot_accuracy_comparison(
            dataset_names=names,
            accuracies=accs,
            title="Cross-Dataset Accuracy Comparison",
            save_path=str(Path(output_dir) / "accuracy_comparison.png"),
        )

    # Save combined results
    combined_path = Path(output_dir) / "all_results.json"
    combined_path.parent.mkdir(parents=True, exist_ok=True)
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    logger.info("All evaluation results saved to %s", output_dir)
    return all_results
