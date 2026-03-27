"""
Dataclass-based configuration system.

Loads ``configs/default.yaml`` and exposes typed, validated config objects.
Supports runtime overrides via dot-notation keyword arguments.
"""

from __future__ import annotations

import os
import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


# ── Dataclass definitions ────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    name: str = "microsoft/phi-3-mini-4k-instruct"
    max_seq_length: int = 512
    dtype: str = "auto"
    quantization: str = "4bit"
    trust_remote_code: bool = True
    use_gradient_checkpointing: bool = True


@dataclass
class LoRAConfig:
    enabled: bool = True
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    task_type: str = "CAUSAL_LM"
    bias: str = "none"
    target_modules: Any = "auto"  # "auto" or list of module names


@dataclass
class TrainingConfig:
    num_epochs: int = 5
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"
    fp16: bool = False
    bf16: bool = True
    max_grad_norm: float = 1.0
    optim: str = "adamw_torch"
    logging_steps: int = 10
    eval_strategy: str = "epoch"
    eval_steps: Optional[int] = None
    save_strategy: str = "epoch"
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_accuracy"
    greater_is_better: bool = True
    report_to: str = "tensorboard"
    dataloader_num_workers: int = 0
    remove_unused_columns: bool = False


@dataclass
class DataConfig:
    cti_mcq_path: str = "E:/slmCyber/data/raw/cti-mcq.tsv"
    cybermetric_train_path: str = "E:/slmCyber/CyberMetricData/raw/train-00000-of-00001-bc9349bb8e74169f.parquet"
    cybermetric_val_path: str = "E:/slmCyber/CyberMetricData/raw/validation-00000-of-00001-3fc6fb4f8b0b716b.parquet"
    seceval_path: str = "E:/slmCyber/SecEvalData/raw/questions.json"
    val_split_ratio: float = 0.15
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None


@dataclass
class EvaluationConfig:
    batch_size: int = 8
    max_new_tokens: int = 5
    do_sample: bool = False
    datasets: List[str] = field(default_factory=lambda: ["cti_mcq", "cybermetric", "seceval"])


@dataclass
class ExperimentConfig:
    seed: int = 42
    name: str = "phi3_cyber_mcq"
    output_dir: str = "outputs"
    models_dir: str = "models"
    logging_dir: str = "logs"
    baseline_subdir: str = "baseline"
    lora_subdir: str = "lora_finetuned"


@dataclass
class PipelineConfig:
    """Top-level configuration aggregating all sub-configs."""
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    # Resolved absolute paths (populated after load)
    project_root: str = ""

    def resolve_paths(self) -> None:
        """Convert relative paths in the config to absolute paths based on project_root."""
        root = Path(self.project_root)
        for attr in ("cti_mcq_path", "cybermetric_train_path",
                      "cybermetric_val_path", "seceval_path"):
            val = getattr(self.data, attr)
            if val and not os.path.isabs(val):
                setattr(self.data, attr, str(root / val))

        for attr in ("output_dir", "models_dir", "logging_dir"):
            val = getattr(self.experiment, attr)
            if val and not os.path.isabs(val):
                setattr(self.experiment, attr, str(root / val))

    @property
    def baseline_model_dir(self) -> str:
        return str(Path(self.experiment.models_dir) / self.experiment.baseline_subdir)

    @property
    def lora_model_dir(self) -> str:
        return str(Path(self.experiment.models_dir) / self.experiment.lora_subdir)


# ── Loading helpers ──────────────────────────────────────────────────────────

def _deep_update(base: dict, overrides: dict) -> dict:
    """Recursively merge *overrides* into *base*."""
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_update(result[key], value)
        else:
            result[key] = value
    return result


def _dict_to_dataclass(cls, data: dict):
    """Instantiate a dataclass from a (possibly partial) dict, ignoring unknown keys."""
    import dataclasses
    field_names = {f.name for f in dataclasses.fields(cls)}
    filtered = {k: v for k, v in data.items() if k in field_names}
    return cls(**filtered)


def load_config(
    config_path: Optional[str] = None,
    project_root: Optional[str] = None,
    **overrides: Any,
) -> PipelineConfig:
    """
    Load a YAML configuration file and return a validated ``PipelineConfig``.

    Parameters
    ----------
    config_path : str, optional
        Path to the YAML file.  Defaults to ``<project_root>/configs/default.yaml``.
    project_root : str, optional
        Root directory of the project.  Defaults to the parent of ``src/``.
    **overrides
        Dot-notation overrides, e.g. ``training__lr=1e-4`` (double underscore
        separates nesting levels).
    """
    if project_root is None:
        # Assume this file lives at <root>/src/config.py
        project_root = str(Path(__file__).resolve().parent.parent)

    if config_path is None:
        config_path = str(Path(project_root) / "configs" / "default.yaml")

    # Load YAML
    with open(config_path, "r", encoding="utf-8") as fh:
        raw: Dict[str, Any] = yaml.safe_load(fh) or {}

    # Apply overrides (flat dot-notation → nested dict)
    if overrides:
        nested: Dict[str, Any] = {}
        for dotted_key, value in overrides.items():
            parts = dotted_key.replace(".", "__").split("__")
            d = nested
            for part in parts[:-1]:
                d = d.setdefault(part, {})
            d[parts[-1]] = value
        raw = _deep_update(raw, nested)

    # Build sub-configs
    cfg = PipelineConfig(
        model=_dict_to_dataclass(ModelConfig, raw.get("model", {})),
        lora=_dict_to_dataclass(LoRAConfig, raw.get("lora", {})),
        training=_dict_to_dataclass(TrainingConfig, raw.get("training", {})),
        data=_dict_to_dataclass(DataConfig, raw.get("data", {})),
        evaluation=_dict_to_dataclass(EvaluationConfig, raw.get("evaluation", {})),
        experiment=_dict_to_dataclass(ExperimentConfig, raw.get("experiment", {})),
        project_root=project_root,
    )

    cfg.resolve_paths()
    return cfg
