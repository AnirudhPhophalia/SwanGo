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

- **Baseline Training** — Full fine-tuning of a pretrained SLM
- **LoRA / QLoRA Fine-Tuning** — Parameter-efficient training (recommended)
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
│   └── default.yaml                 # ⚙️ All hyperparameters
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
│   │   ├── trainer.py               # Full training pipeline (grad accum, LR schedule, eval)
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
│   ├── run_baseline.py              # 🏃 Baseline training pipeline
│   ├── run_lora_finetune.py         # 🏃 LoRA fine-tuning pipeline
│   └── run_evaluation.py            # 🏃 Standalone evaluation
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

> **Note**: Baseline (full fine-tune) requires 16+ GB VRAM. LoRA/QLoRA with 4-bit quantization can run on 8 GB.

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

### Step 5: Delete Old Source Files

If upgrading from the old prototype code, remove the old files:

```bash
# Windows PowerShell
Remove-Item src\data\load_dataset.py, src\data\prepare_dataset.py -Force -ErrorAction SilentlyContinue
Remove-Item src\model\model.py -Force -ErrorAction SilentlyContinue
Remove-Item src\training\train.py -Force -ErrorAction SilentlyContinue
Remove-Item src\evaluation\evaluate.py, src\evaluation\evaluate_cybermetric.py, src\evaluation\evaluate_seceval.py -Force -ErrorAction SilentlyContinue
Remove-Item src\inference\inference.py -Force -ErrorAction SilentlyContinue
Remove-Item src\visualisation -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item src\debug -Recurse -Force -ErrorAction SilentlyContinue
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

All settings are in `configs/default.yaml`. Key settings:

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
  learning_rate: 2.0e-4

data:
  cti_mcq_path: "data/raw/cti-mcq.tsv"
  val_split_ratio: 0.15

experiment:
  seed: 42
  name: "phi3_cyber_mcq"
```

---

## Step-by-Step Run Guide

### 🔥 Stage 1: LoRA Fine-Tuning (Recommended — Start Here)

This is the **recommended first run**. Uses 4-bit quantization + LoRA so it fits on 8 GB GPUs.

```bash
# From the SwanGo/ root directory, with venv activated:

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

**Expected time**: ~30-60 min on a single GPU (RTX 3090/4090)

#### Quick Test Run (Small Subset)

To verify everything works before a full run:

```bash
python scripts/run_lora_finetune.py --overrides data__max_train_samples=50 data__max_eval_samples=20 training__num_epochs=2
```

---

### 🔥 Stage 2: Baseline Training (Full Fine-Tune)

Full fine-tuning without LoRA — requires more GPU memory but can achieve higher accuracy.

```bash
python scripts/run_baseline.py
```

> ⚠️ Requires 16+ GB VRAM. Uses fp16 without quantization.

**Quick test:**
```bash
python scripts/run_baseline.py --overrides data__max_train_samples=50 data__max_eval_samples=20 training__num_epochs=2
```

---

### 🔥 Stage 3: Standalone Evaluation

Evaluate a previously trained model without re-training:

```bash
# Evaluate LoRA model on all datasets
python scripts/run_evaluation.py --model-path models/lora_finetuned --model-type lora

# Evaluate baseline model
python scripts/run_evaluation.py --model-path models/baseline --model-type baseline

# Evaluate on specific datasets only
python scripts/run_evaluation.py --model-path models/lora_finetuned --model-type lora --datasets cti_mcq cybermetric

# Evaluate with custom batch size
python scripts/run_evaluation.py --model-path models/lora_finetuned --model-type lora --batch-size 16
```

---

### 🔥 Stage 4: View Training Logs

```bash
tensorboard --logdir logs/
```

Then open `http://localhost:6006` in your browser.

---

### 🔥 Stage 5: Experiment with Hyperparameters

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
| CTI-MCQ | TSV | ~2K questions | Primary training dataset |
| CyberMetric | Parquet | ~10K questions | Evaluation benchmark |
| SecEval | JSON | ~2K questions | Evaluation benchmark |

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
| CUDA out of memory | Reduce `training.per_device_batch_size` to 1, or reduce `model.max_seq_length` to 256 |
| Model download slow | Set `HF_HOME` in `.env` to a fast disk. Models are cached after first download |
| `trust_remote_code` warning | This is normal for Phi-3. The config has `trust_remote_code: true` |
| Loss not decreasing | Try reducing `training.learning_rate` to `5e-5` |
| Low accuracy on CyberMetric/SecEval | These are out-of-distribution; accuracy will be lower than CTI-MCQ. This is expected |

---

## License

This project is for research and academic purposes.

---

## Citation

If you use this pipeline in your research, please cite the relevant datasets:
- CTI-MCQ
- CyberMetric
- SecEval
