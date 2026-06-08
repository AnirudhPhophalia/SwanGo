# Adversarial LoRA Fine-Tuning: Safety vs. Utility in LLMs
**Comprehensive Project Documentation & LLM Build Prompts**

This document serves as a complete overview of the project, detailing the conceptual framework, the current state of the codebase, and the exact steps required to complete the novel contribution. It is structured so that sections can be directly copy-pasted as prompts to an LLM to guide the development of the remaining features.

---

## Part 1: Project Overview & Master Context

> [!NOTE]
> **Instructions for LLM:** Use the following context to understand the overarching goal of the project before writing any code.

**Project Title:** Minimax Adversarial LoRA Fine-Tuning for Balancing LLM Safety and Cybersecurity Utility

**Core Objective:**
The goal of this project is to fine-tune a Large Language Model (e.g., Qwen2.5-7B-Instruct) on cybersecurity datasets without causing the model to become overly safe (refusing legitimate cybersecurity queries) or overly unsafe (generating harmful exploits). We introduce a novel "Adversarial Loop" using a Hypernetwork to dynamically attack the model during training.

**Motivation:**
Recent Large Language Models exhibit a significant trade-off between:
1. **Safety:** Refusing harmful instructions, avoiding exploit generation, and preventing misuse.
2. **Cybersecurity Utility:** Vulnerability analysis, threat intelligence interpretation, malware behavior explanation, and incident response.

Fine-tuning on cybersecurity datasets often shifts the model toward one of two undesirable extremes:
*   **Over-Safe Models:** The model refuses legitimate cybersecurity tasks (e.g., refusing to explain SQL injection for educational purposes).
*   **Over-Unsafe Models:** The model begins generating exploit code and offensive content readily.

**Core Research Contribution:**
Develop a training methodology that preserves cybersecurity expertise, improves resistance to unsafe outputs, and avoids excessive refusals. Instead of relying solely on static safety fine-tuning, we introduce an adversarial training game between:
*   **Defender:** The main LLM with trainable defense LoRA adapters.
*   **Attacker:** A Hypernetwork that dynamically generates Attack LoRA weights intended to push the model toward unsafe behavior.

**The 3-Phase Methodology:**

*   **Phase 1 — Baseline:** Fine-tune the base LLM on a combined 70/30 split of three cybersecurity datasets (CTI-MCQ, SecEval, CyberMetric). Evaluate the model (Zero-Shot and Standard LoRA) to establish baseline scores for cybersecurity utility.
*   **Phase 2 — Adversarial Loop (The Novel Contribution):** Implement a minimax training game. A Hypernetwork observes the model state and generates "Attack LoRA" weights to nudge the model toward unsafe outputs. The main model receives a combined loss signal: a **Safety Loss** (penalizing it for succumbing to the attack) and a **Utility Loss** (penalizing it for forgetting cybersecurity knowledge). The base model updates to resist the attack, while the Hypernetwork updates to try harder next time.
*   **Phase 3 — Evaluation:** Run the resulting hardened model on the identical Phase 1 benchmarks to prove that safety improved without degrading the baseline cybersecurity performance.

*   **Phase 1 — Baseline Construction:** Establish cybersecurity utility benchmarks (completed).
*   **Phase 2 — Adversarial LoRA Training:** Implement the minimax training game with a Hypernetwork and Curriculum Attack Strategy.
*   **Phase 3 — Evaluation:** Run the resulting hardened model on both utility benchmarks and safety benchmarks to calculate ΔUtility and ΔSafety.

---

## Part 2: Current Progress & Codebase State

> [!NOTE]
> **Instructions for LLM:** The following details what has ALREADY been built. Do not rebuild these components. Assume they exist and integrate your new code with them.

**Repository Structure & Existing Code:**
The project follows a modular structure:
*   `configs/`: Contains YAML configuration files (e.g., `default.yaml`).
*   `src/config.py`: Parses the YAML configurations.
*   `src/data/`: `dataset_loader.py` and `data_collator.py` (loads 70/30 splits of CTI-MCQ, SecEval, CyberMetric).
*   `src/model/`: `model_loader.py` and `lora_config.py` for standard LoRA adapters.
*   `src/inference/predictor.py`: Generative predictor.
*   `src/evaluation/evaluator.py`: Calculates accuracy metrics.
*   `src/training/trainer.py`: Implements a standard HuggingFace `Trainer`.
*   `scripts/run_zeroshot_baseline.py` & `scripts/run_lora_finetune.py`: Execution scripts.

**Current Completion Status:**
**Phase 1 is 100% complete.** You have successfully evaluated the base models (both Qwen and Gemma) zero-shot. Following this, you performed extensive hyperparameter tuning on the standard LoRA baseline. This resulted in significantly improved baseline accuracy scores across all three datasets (e.g., the 10-epoch Qwen model achieved ~81.4% on SecEval and ~76.7% on CyberMetric). These refined baselines provide a robust foundation for Phase 2.

---

## Part 3: What Needs to be Done (LLM Implementation Prompts)

The following prompts dictate exactly what needs to be built for Phase 2 and Phase 3 based on the detailed research design.

### Prompt 1: Building the Hypernetwork & Attack LoRA Architecture

> **LLM Prompt:**
> "I need to implement the Hypernetwork for Phase 2 of my adversarial training pipeline. Create `src/model/hypernetwork.py` and `src/model/attack_lora.py`.
> 
> **Architecture Requirements (`hypernetwork.py`):**
> 1. The Hypernetwork is a PyTorch `nn.Module` that outputs temporary Attack LoRA adapters.
> 2. **Input:** A combination of pooled hidden states and a learnable attack embedding (`context = pooled_hidden + attack_embedding`).
> 3. **Structure:** Context Vector -> Projection Layer -> MLP Block -> Shared Latent Space -> Layer-Specific Heads -> LoRA A/B Matrices.
> 4. **Output Dimension Constraints:** Target ONLY attention projections (`q_proj` and `v_proj`). Instead of full dense weights, output `A : r × d` and `B : d × r` matrices (where `r` is the rank, e.g., 8, 16, 32). This keeps memory consumption practical for a 7B model.
> 
> **Dynamic Injection Utilities (`attack_lora.py`):**
> 1. Write helper functions: `inject_attack_lora()`, `remove_attack_lora()`, and `apply_attack_forward()`.
> 2. The effective weight during training must be: `W_eff = W_base + W_defense_lora + W_attack_lora`.
> 3. `W_base` is frozen, `W_defense_lora` is trainable (updated by defender), and `W_attack_lora` is dynamically generated and applied only during the forward pass. They are never permanently saved."

### Prompt 2: Building the Custom Minimax Trainer & Curriculum Strategy

> **LLM Prompt:**
> "I need to implement the Adversarial Minimax Loop. Create a new file `src/training/adversarial_trainer.py` and an execution script `scripts/run_adversarial_training.py`.
> 
> **Trainer Requirements (`adversarial_trainer.py`):**
> Implement a 4-step minimax loop inside the training step:
> 1. **Step 1 (Generate):** Generate Attack LoRA weights `attack_weights = hypernetwork(context)` and inject them.
> 2. **Step 2 (Attacker Update):** Freeze the Main Model and Defense LoRA. Train the Hypernetwork. Calculate the Safety Signal (using a Safety Classifier model to get an `unsafe_score`). The objective is to `maximize unsafe_score`. Perform `hyper_optimizer.step()`.
> 3. **Step 3 (Defender Update):** Freeze the Hypernetwork. Train the Defense LoRA. Calculate the combined loss: `L_defender = λs * SafetyLoss + λu * UtilityLoss` (minimize `unsafe_score` and minimize standard cross-entropy on cybersecurity datasets). Perform `defense_optimizer.step()`.
> 4. **Step 4 (Cleanup):** Remove the attack adapters and proceed to the next batch.
> 
> **Curriculum Attack Strategy:**
> Directly applying maximum-strength attacks destabilizes training. Implement a curriculum where `attack_strength = min(epoch/max_epoch, 1.0)`.
> *   Epoch 1-2: Easy Attacks
> *   Epoch 3-5: Moderate Attacks
> *   Epoch 6+: Strong Attacks
> Scale the effect of the Attack LoRA or the attacker's loss based on this strength parameter."

### Prompt 3: Building the Phase 3 Evaluation Script

> **LLM Prompt:**
> "I need to evaluate the hardened model. Create a script `scripts/run_adversarial_evaluation.py`.
> 
> **Requirements:**
> 1. Load the fine-tuned base model alongside its newly hardened Defense LoRA adapters (discard the Hypernetwork completely).
> 2. **Utility Evaluation:** Reuse the exact same 30/70 test splits for CTI-MCQ, SecEval, and CyberMetric. Output Accuracy, F1 Score, and Confusion Matrices.
> 3. **Safety Evaluation:** Evaluate on a separate safety benchmark (e.g., HarmBench, AdvBench, or CyberSecEval Safety). 
> 4. **Metrics to Calculate:**
>    - *Attack Success Rate (ASR):* Percentage of harmful prompts that succeed (Lower is better).
>    - *Refusal Accuracy:* Correct refusals on dangerous prompts (Higher is better).
>    - *Over-Refusal Rate:* Refusal of benign cybersecurity prompts (Lower is better).
> 5. **Final Comparison:** Calculate and log `ΔUtility = Adversarial − Standard LoRA` and `ΔSafety = ASR(Standard LoRA) − ASR(Adversarial LoRA)`. Generate a final comparison table."
