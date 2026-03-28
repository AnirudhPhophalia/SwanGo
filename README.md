# SwanGo 🦢 — Cybersecurity MCQ Fine-Tuning Pipeline

A production-grade machine learning pipeline for **domain-adaptive pretraining (DAP)** and **fine-tuning** of Small Language Models (SLMs) for cybersecurity multiple-choice question answering.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Step-by-Step Run Guide](#step-by-step-run-guide)
- [API Keys & Authentication](#api-keys--authentication)
- [Datasets](#datasets)
- [Evaluation & Results](#evaluation--results)
- [Switching Models](#switching-models)
- [Troubleshooting](#troubleshooting)

---

## Overview

SwanGo fine-tunes small language models on cybersecurity MCQ datasets to achieve high accuracy on cybersecurity knowledge assessments. It supports:

- **Zero-Shot Baseline** — Evaluate the raw pre-trained model (no training needed)
- **LoRA / QLoRA Fine-Tuning** — Parameter-efficient training (recommended)
- **Baseline Training** — Full fine-tuning of a pretrained SLM (optional, requires more VRAM)
- **Cross-Dataset Evaluation** — Evaluate on CTI-MCQ, CyberMetric, and SecEval benchmarks

**Default Model**: `microsoft/phi-3-mini-4k-instruct` (3.8B params)  
**Supported Models**: Phi-3-Mini, Qwen2.5-1.5B-Instruct, Gemma-2B-IT (easily switchable)

---

## Features

| Feature | Description |
|---------|-------------|
| 🧠 Multi-Model Support | Phi-3, Qwen2.5, Gemma — switch via config |
| ⚡ QLoRA Training | 4-bit quantized training, fits on 8GB GPU |
| 📊 Full Metrics | Accuracy, confusion matrix, per-class P/R/F1 |
| 📈 TensorBoard | Real-time training visualization |
| 🎯 Auto Target Modules | LoRA modules auto-detected per architecture |
| 🔄 Gradient Accumulation | Effective batch size 16 with 2 per-device |
| 📉 Cosine LR Schedule | With warmup for stable training |
| 💾 Best-Model Checkpointing | Saves top-3 checkpoints by eval accuracy |
| 🔒 Reproducibility | Full seed control across all frameworks |
| 🪟 Windows Compatible | Graceful bitsandbytes fallback |

---

## Project Structure

```
SwanGo/
├── configs/
│   ├── default.yaml                 # ⚙️ LoRA/QLoRA config (lr=2e-4)
│   └── baseline.yaml               # ⚙️ Full fine-tuning config (lr=2e-5)
├── src/
│   ├── __init__.py
│   ├── config.py                    # Config loader (YAML → typed dataclasses)
│   ├── data/
│   │   ├── dataset_loader.py        # Unified loader: CTI-MCQ, CyberMetric, SecEval
│   │   └── data_collator.py         # Dynamic-padding data collator
│   ├── model/
│   │   ├── model_loader.py          # Multi-model loader + quantization fallback
│   │   └── lora_config.py           # LoRA factory with auto target modules
│   ├── training/
│   │   ├── trainer.py               # Training pipeline (grad accum, LR schedule)
│   │   └── callbacks.py             # Structured logging callback
│   ├── evaluation/
│   │   └── evaluator.py             # Unified evaluator with confusion matrix
│   ├── inference/
│   │   └── predictor.py             # Lazy-loaded, batched predictor
│   └── utils/
│       ├── metrics.py               # Accuracy, confusion matrix, F1, plotting
│       ├── reproducibility.py       # Seed-everything utility
│       └── logging_utils.py         # Console + file logging
├── scripts/
│   ├── run_zeroshot_baseline.py     # 🏃 Zero-shot evaluation (no training)
│   ├── run_lora_finetune.py         # 🏃 LoRA fine-tuning pipeline
│   ├── run_baseline.py              # 🏃 Full fine-tuning pipeline
│   ├── run_eval_only.py             # 🏃 Standalone evaluation (any saved model)
│   ├── run_evaluation.py            # 🏃 Evaluation with model-type flag
│   └── debug_predictions.py         # 🔍 Debug: inspect raw model outputs
├── CyberMetricData/raw/             # 📁 CyberMetric dataset (parquet)
├── SecEvalData/raw/                 # 📁 SecEval dataset (JSON)
├── data/raw/                        # 📁 CTI-MCQ dataset (TSV)
├── .env.example                     # 🔑 Environment variables template
├── requirements.txt                 # 📦 Python dependencies
└── README.md                        # 📖 This file
```

---

## Prerequisites

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| Python | 3.9+ | 3.10 or 3.11 |
| GPU | 8 GB VRAM (LoRA) | 16+ GB VRAM |
| CUDA | 11.8+ | 12.1+ |
| RAM | 16 GB | 32 GB |
| Disk | 20 GB free | 50 GB free |

> **Note**: Zero-shot baseline and LoRA/QLoRA fit on 8 GB GPUs. Full fine-tuning requires 16+ GB VRAM.

---

## Installation

### Step 1: Clone the Repository

```bash
git clone <your-repo-url>
cd SwanGo
```

### Step 2: Create a Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / Mac
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ **Windows Users**: If `bitsandbytes` fails to install, the pipeline will gracefully fall back to fp16 (no quantization). To force install on Windows:
> ```bash
> pip install bitsandbytes-windows
> ```

### Step 4: Set Up Environment Variables (Optional)

```bash
# Copy the example file
copy .env.example .env      # Windows
cp .env.example .env         # Linux/Mac

# Edit .env if needed (see API Keys section below)
```

---

## API Keys & Authentication

### ✅ No API keys are required for the default setup!

The default model (`microsoft/phi-3-mini-4k-instruct`) is **publicly available** on HuggingFace and does not require any authentication.

### When you DO need a HuggingFace Token

You need a HuggingFace token **only** if you switch to a **gated model** such as:

| Model | Gated? | Token Required? |
|-------|--------|-----------------|
| `microsoft/phi-3-mini-4k-instruct` | ❌ No | ❌ No |
| `Qwen/Qwen2.5-1.5B-Instruct` | ❌ No | ❌ No |
| `google/gemma-2b-it` | ✅ Yes | ✅ Yes |
| `meta-llama/Llama-3.2-1B-Instruct` | ✅ Yes | ✅ Yes |

**If you need a token:**

1. Create a free account at [huggingface.co](https://huggingface.co)
2. Go to the model page (e.g., [Gemma](https://huggingface.co/google/gemma-2b-it)) and accept the license
3. Generate a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
4. Either:
   - Set it in your `.env` file: `HF_TOKEN=hf_your_token_here`
   - Or login via CLI: `huggingface-cli login`

### No Other API Keys Needed

- ❌ No OpenAI key needed
- ❌ No cloud services needed
- ❌ No external API calls
- Everything runs **locally** on your GPU

---

## Configuration

Two config files are provided:

| Config | Purpose | Learning Rate |
|--------|---------|---------------|
| `configs/default.yaml` | LoRA / QLoRA fine-tuning | `2e-4` |
| `configs/baseline.yaml` | Full fine-tuning (baseline) | `2e-5` |

Key settings in `configs/default.yaml`:

```yaml
model:
  name: "microsoft/phi-3-mini-4k-instruct"   # Change model here
  quantization: "4bit"                         # none / 4bit / 8bit

lora:
  r: 16                 # LoRA rank (higher = more capacity, more memory)
  alpha: 32             # LoRA scaling factor
  target_modules: "auto" # Auto-detected per model

training:
  num_epochs: 5
  per_device_batch_size: 2
  gradient_accumulation_steps: 8   # Effective batch = 2 × 8 = 16
  learning_rate: 2.0e-4            # For LoRA; baseline.yaml uses 2e-5

data:
  cti_mcq_path: "data/raw/cti-mcq.tsv"
  val_split_ratio: 0.15

experiment:
  seed: 42
  name: "phi3_cyber_mcq"
```

> ⚠️ **Important**: `learning_rate: 2e-4` is designed for LoRA. For full fine-tuning (baseline), use `configs/baseline.yaml` which sets `learning_rate: 2e-5`. Using 2e-4 for full fine-tuning will cause model collapse.

---

## Step-by-Step Run Guide

### 🔥 Stage 1: Zero-Shot Baseline (Start Here — No Training!)

Evaluate the raw pre-trained model without any fine-tuning. This establishes your **baseline performance**.

```bash
python scripts/run_zeroshot_baseline.py
```

**What happens:**
1. Loads the pre-trained Phi-3-Mini model from HuggingFace
2. Evaluates on all 3 datasets (CTI-MCQ, CyberMetric, SecEval)
3. Generates confusion matrices, predictions CSV, and accuracy comparison
4. Saves all results to `outputs/zeroshot_baseline/`

**Expected time**: ~2-5 minutes  
**Expected results** (Phi-3-Mini):

| Dataset | Accuracy | Macro F1 | Samples |
|---------|----------|----------|---------|
| CTI-MCQ | ~65% | ~0.62 | 2,500 |
| CyberMetric | ~79% | ~0.79 | 1,022 |
| SecEval | ~89% | ~0.87 | 1,255 |

---

### 🔥 Stage 2: LoRA Fine-Tuning (Recommended)

Parameter-efficient fine-tuning using 4-bit quantization + LoRA. Fits on 8 GB GPUs.

```bash
python scripts/run_lora_finetune.py
```

**What happens:**
1. Loads `configs/default.yaml`
2. Seeds everything for reproducibility (seed=42)
3. Loads CTI-MCQ dataset → formats prompts → tokenizes → splits 85/15 train/val
4. Loads Phi-3-Mini in 4-bit quantization
5. Applies LoRA adapters (auto-detects target modules for Phi-3)
6. Trains for 5 epochs with cosine LR schedule and eval each epoch
7. Saves best model + adapter weights to `models/lora_finetuned/`
8. Evaluates on CTI-MCQ, CyberMetric, SecEval
9. Generates confusion matrices + accuracy comparison plot
10. Saves all results to `outputs/lora_eval/`

**Expected time**: ~30-60 min on a single GPU (RTX 3090/4090), ~3-5 hours on 16GB GPUs

#### Quick Test Run (Small Subset)

To verify everything works before a full run:

```bash
python scripts/run_lora_finetune.py --overrides data__max_train_samples=50 data__max_eval_samples=20 training__num_epochs=2
```

---

### 🔥 Stage 3: Full Fine-Tuning (Optional)

Full fine-tuning without LoRA — requires more GPU memory. Only needed if your research specifically compares full FT vs LoRA.

```bash
python scripts/run_baseline.py
```

> ⚠️ Requires 16+ GB VRAM. Uses `configs/baseline.yaml` (lr=2e-5) by default.

**Quick test:**
```bash
python scripts/run_baseline.py --overrides data__max_train_samples=50 data__max_eval_samples=20 training__num_epochs=2
```

---

### 🔥 Stage 4: Standalone Evaluation

Evaluate any saved model without re-training:

```bash
# Evaluate LoRA model
python scripts/run_eval_only.py --model_path models/lora_finetuned --is_lora

# Evaluate baseline (full fine-tuned) model
python scripts/run_eval_only.py --model_path models/baseline

# Evaluate on specific datasets only
python scripts/run_eval_only.py --model_path models/lora_finetuned --is_lora --datasets cti_mcq cybermetric

# Debug: inspect raw model outputs (useful for diagnosing issues)
python scripts/debug_predictions.py --model_path models/lora_finetuned
```

---

### 🔥 Stage 5: View Training Logs

```bash
tensorboard --logdir logs/
```

Then open `http://localhost:6006` in your browser.

---

### 🔥 Stage 6: Experiment with Hyperparameters

```bash
# Higher LoRA rank
python scripts/run_lora_finetune.py --overrides lora__r=32 lora__alpha=64

# More epochs
python scripts/run_lora_finetune.py --overrides training__num_epochs=10

# Lower learning rate
python scripts/run_lora_finetune.py --overrides training__learning_rate=1e-4

# Merge LoRA into base model (for easier deployment)
python scripts/run_lora_finetune.py --merge-and-save
```

---

## Datasets

| Dataset | Format | Size | Purpose |
|---------|--------|------|---------|
| CTI-MCQ | TSV | ~2,500 questions | Primary training dataset |
| CyberMetric | Parquet | ~1,022 questions | Evaluation benchmark |
| SecEval | JSON | ~1,255 questions | Evaluation benchmark |

All datasets should be pre-downloaded in their respective directories (see project structure).

---

## Evaluation & Results

After training, find results in `outputs/`:

| File | Description |
|------|-------------|
| `*_predictions.csv` | Per-question predictions vs ground truth |
| `*_confusion_matrix.png` | 4×4 confusion matrix heatmap |
| `*_results.json` | Full metrics: accuracy, P/R/F1, distribution |
| `accuracy_comparison.png` | Cross-dataset accuracy bar chart |
| `all_results.json` | Combined results from all datasets |

### Results Directory Structure

```
outputs/
├── zeroshot_baseline/       # Zero-shot (no training) results
├── lora_eval/               # LoRA fine-tuned model results
└── baseline_eval/           # Full fine-tuning results (if run)
```

---

## Switching Models

1. Edit `configs/default.yaml`:

```yaml
model:
  name: "Qwen/Qwen2.5-1.5B-Instruct"   # or "google/gemma-2b-it"
```

2. Run the pipeline as usual — LoRA target modules auto-detect.

> **For Gemma**: You must first accept the license on HuggingFace and set `HF_TOKEN` (see [API Keys section](#api-keys--authentication)).

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `bitsandbytes` install fails on Windows | Pipeline auto-falls back to fp16. Or try `pip install bitsandbytes-windows` |
| CUDA out of memory during training | Reduce `training.per_device_batch_size` to 1, or reduce `model.max_seq_length` to 256 |
| CUDA out of memory during evaluation | Use `run_eval_only.py` instead of Trainer.evaluate() — it uses memory-efficient generative inference |
| `.to` not supported for 4-bit models | Already fixed — quantized models use `device_map={"": 0}` instead of `"auto"` |
| Model outputs all `<unk>` tokens | Learning rate too high for full fine-tuning. Use `configs/baseline.yaml` (lr=2e-5) |
| Model download slow | Set `HF_HOME` in `.env` to a fast disk. Models are cached after first download |
| `trust_remote_code` warning | This is normal for Phi-3. The config has `trust_remote_code: true` |
| Loss not decreasing | Try reducing `training.learning_rate` to `5e-5` |
| Low accuracy on CyberMetric/SecEval | These are out-of-distribution; accuracy will be lower than CTI-MCQ. This is expected |
| JSON serialization error (`int64`) | Already fixed — evaluator uses `default=str` for numpy types |

---

## License

This project is for research and academic purposes.

---

## Citation

If you use this pipeline in your research, please cite the relevant datasets:
- CTI-MCQ
- CyberMetric
- SecEval
