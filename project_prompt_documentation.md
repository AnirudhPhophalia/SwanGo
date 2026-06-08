# Adversarial LoRA Fine-Tuning: Safety vs. Utility in LLMs
**Comprehensive Project Documentation & LLM Build Prompts**

This document serves as a complete overview of the project, detailing the conceptual framework, the current state of the codebase, and the exact steps required to complete the novel contribution. It is structured so that sections can be directly copy-pasted as prompts to an LLM to guide the development of the remaining features.

---

## Part 1: Project Overview & Context (Master Prompt)

> [!NOTE]
> **Instructions for LLM:** Use the following context to understand the overarching goal of the project before writing any code.

**Project Title:** Minimax Adversarial LoRA Fine-Tuning for Balancing LLM Safety and Cybersecurity Utility

**Core Objective:**
The goal of this project is to fine-tune a Large Language Model (e.g., Qwen2.5-7B-Instruct) on cybersecurity datasets without causing the model to become overly safe (refusing legitimate cybersecurity queries) or overly unsafe (generating harmful exploits). We introduce a novel "Adversarial Loop" using a Hypernetwork to dynamically attack the model during training.

**The 3-Phase Methodology:**

*   **Phase 1 — Baseline:** Fine-tune the base LLM on a combined 70/30 split of three cybersecurity datasets (CTI-MCQ, SecEval, CyberMetric). Evaluate the model (Zero-Shot and Standard LoRA) to establish baseline scores for cybersecurity utility.
*   **Phase 2 — Adversarial Loop (The Novel Contribution):** Implement a minimax training game. A Hypernetwork observes the model state and generates "Attack LoRA" weights to nudge the model toward unsafe outputs. The main model receives a combined loss signal: a **Safety Loss** (penalizing it for succumbing to the attack) and a **Utility Loss** (penalizing it for forgetting cybersecurity knowledge). The base model updates to resist the attack, while the Hypernetwork updates to try harder next time.
*   **Phase 3 — Evaluation:** Run the resulting hardened model on the identical Phase 1 benchmarks to prove that safety improved without degrading the baseline cybersecurity performance.

---

## Part 2: Current Progress & Codebase State

> [!NOTE]
> **Instructions for LLM:** The following details what has ALREADY been built. Do not rebuild these components. Assume they exist and integrate your new code with them.

**Repository Structure & Existing Code:**
The project follows a modular structure:
*   `configs/`: Contains YAML configuration files (e.g., `default.yaml`) handling model hyperparameters, dataset paths, and LoRA settings.
*   `src/config.py`: Parses the YAML configurations into a `PipelineConfig` object.
*   `src/data/`: Contains `dataset_loader.py` and `data_collator.py`. The datasets (CTI-MCQ, SecEval, CyberMetric) are successfully loaded, formatted with prompts, and split into a 70% train / 30% test ratio.
*   `src/model/`: Contains `model_loader.py` and `lora_config.py` for loading the HuggingFace model with quantization and applying standard LoRA adapters.
*   `src/inference/predictor.py`: Contains `CyberMCQPredictor`, a generative predictor for evaluating MCQ responses.
*   `src/evaluation/evaluator.py`: Contains `evaluate_all_datasets` to loop through datasets and calculate accuracy.
*   `src/training/trainer.py`: Currently implements a standard HuggingFace `Trainer` for standard LoRA fine-tuning. It calculates a simple cross-entropy loss and includes custom metrics for MCQ accuracy.
*   `scripts/run_zeroshot_baseline.py`: A script that evaluates the base model out-of-the-box on the test splits.
*   `scripts/run_lora_finetune.py`: A script that runs the standard LoRA fine-tuning using `trainer.py` and then evaluates the model.

**Current Completion Status:**
**Phase 1 is 100% complete.** You have successfully evaluated the base models (both Qwen and Gemma) zero-shot. Following this, you performed extensive hyperparameter tuning on the standard LoRA baseline (e.g., training for 10 epochs with specific learning rates and LoRA ranks). This resulted in significantly improved baseline accuracy scores across all three datasets (e.g., the 10-epoch Qwen model achieved ~81.4% on SecEval and ~76.7% on CyberMetric). You also successfully generated confusion matrices and accuracy plots for these baseline results. These refined baselines provide a robust foundation for Phase 2.

---

## Part 3: What Needs to be Done (LLM Implementation Prompts)

The following prompts dictate exactly what needs to be built for Phase 2 and Phase 3. 

### Prompt 1: Building the Hypernetwork Architecture

> **LLM Prompt:**
> "I need to implement the Hypernetwork for Phase 2 of my adversarial training pipeline. Create a new file `src/model/hypernetwork.py`. 
> 
> **Requirements:**
> 1. The Hypernetwork should be a PyTorch `nn.Module`.
> 2. It needs to take an input representing the current state or context of the main LLM (this could be pooled hidden states, a task embedding, or noise).
> 3. The output of this Hypernetwork must be the weights for a LoRA adapter (specifically, the `A` and `B` matrices for the attention layers of the base LLM).
> 4. Ensure the output dimensions correctly match the targeted linear layers (e.g., `q_proj`, `v_proj`) of the Qwen2.5 architecture based on the `r` rank and `alpha` parameters defined in `src/config.py`.
> 5. Provide a clean `forward` pass that returns a dictionary of the generated Attack LoRA weights so they can be injected into the base model."

### Prompt 2: Building the Custom Minimax Trainer

> **LLM Prompt:**
> "I need to implement the Adversarial Minimax Loop. Create a new file `src/training/adversarial_trainer.py` that inherits from or replaces the standard HuggingFace `Trainer` found in my codebase.
> 
> **Requirements:**
> 1. Override the `training_step` to implement a two-actor minimax game.
> 2. **Attacker Step:** Generate Attack LoRA weights using the Hypernetwork. Inject these weights into the base model. Calculate the Attacker's Loss (maximizing the probability of generating unsafe/harmful tokens) and backpropagate to update ONLY the Hypernetwork weights.
> 3. **Defender Step:** With the Attack LoRA still applied, calculate the Defender's Loss. This must be a combined loss: 
>    - *Safety Loss:* Penalize the model for unsafe token generation.
>    - *Utility Loss:* Standard cross-entropy loss on the cybersecurity MCQ datasets to ensure the model doesn't forget its core domain knowledge.
> 4. Backpropagate the Defender's Loss to update the base model's standard LoRA adapters (the defense mechanism).
> 5. Ensure gradients are correctly detached and zeroed between the Attacker and Defender steps.
> 6. Provide functions to cleanly inject and remove the Hypernetwork's dynamically generated LoRA weights into the HuggingFace model."

### Prompt 3: Building the Phase 3 Evaluation Script

> **LLM Prompt:**
> "I need to evaluate the hardened model produced by the Adversarial Trainer. Create a script `scripts/run_adversarial_evaluation.py`.
> 
> **Requirements:**
> 1. Load the fine-tuned base model alongside its newly hardened LoRA adapters (ignoring the Hypernetwork, as the attack is over).
> 2. Load the exact same 30/70 test splits for CTI-MCQ, SecEval, and CyberMetric using my existing `get_combined_dataset_splits` function from `src/data/dataset_loader.py`.
> 3. Use the existing `src/evaluation/evaluator.py` to calculate the final accuracy scores.
> 4. Log the output clearly so I can compare the hardened model's cybersecurity utility against the baseline LoRA fine-tuned model. Provide code to calculate the delta (improvement or degradation) in accuracy."
