import json
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.inference.inference import predict


def parse_choices(choices):
    parsed = {}

    for c in choices:
        key, value = c.split(":", 1)
        parsed[key.strip()] = value.strip()

    return parsed


def evaluate_seceval():
    repo_root = Path(__file__).resolve().parents[2]

    data_path = repo_root / "SecEvalData" / "raw" / "questions.json"

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    correct = 0
    total = len(data)

    for item in data:
        choices = parse_choices(item["choices"])

        prompt = f"""You are given a cybersecurity MCQ.

Question: {item['question']}

Options:
A) {choices.get('A', '')}
B) {choices.get('B', '')}
C) {choices.get('C', '')}
D) {choices.get('D', '')}

Answer:
"""

        pred = predict(prompt)
        gt = item["answer"]

        if pred == gt:
            correct += 1

    acc = correct / total

    print(f"\nSecEval Results:")
    print(f"Total: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {acc:.4f}")


if __name__ == "__main__":
    evaluate_seceval()
