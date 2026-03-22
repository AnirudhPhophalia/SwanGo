from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

base_model = "microsoft/phi-3-mini-4k-instruct"
model_path = _REPO_ROOT / "models" / "baseline_phi3"

device = "cuda" if torch.cuda.is_available() else "cpu"

# 🔥 ALWAYS load tokenizer from base model (safe)
tokenizer = AutoTokenizer.from_pretrained(base_model)

# load trained model
model = AutoModelForCausalLM.from_pretrained(str(model_path)).to(device)
model.eval()


def predict(prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2,
            do_sample=False
        )

    # 🔥 ONLY take generated tokens (IMPORTANT FIX)
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    decoded = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    # 🔥 clean extraction
    if len(decoded) > 0:
        first_char = decoded[0]
        if first_char in ["A", "B", "C", "D"]:
            return first_char

    return "X"


if __name__ == "__main__":
    print("Model loaded")

    test_prompt = """You are given a cybersecurity MCQ.

Question: What does CIA triad stand for?

Options:
A) Confidentiality, Integrity, Availability
B) Control, Integrity, Access
C) Confidentiality, Identity, Access
D) Control, Identity, Availability

Answer:
"""

    print("Prediction:", predict(test_prompt))
