import pandas as pd
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.inference.inference import predict


def format_options(info_text):
    lines = info_text.split("\n")
    options = {}

    for line in lines:
        if ":" in line:
            key, val = line.split(":", 1)
            options[key.strip()] = val.strip()

    return f"""A) {options.get('A', '')}
B) {options.get('B', '')}
C) {options.get('C', '')}
D) {options.get('D', '')}"""


def evaluate():
    repo_root = Path(__file__).resolve().parents[2]

    val_path = repo_root / "CyberMetricData" / "raw" / "validation-00000-of-00001-3fc6fb4f8b0b716b.parquet"

    df = pd.read_parquet(val_path)

    correct = 0
    total = len(df)

    for _, row in df.iterrows():

        options_text = format_options(row["info"])

        prompt = f"""You are a cybersecurity expert.

{row['instruction']}

{row['input']}

Options:
{options_text}

Answer:
"""

        pred = predict(prompt)

        # ground truth may contain text → extract letter
        gt = str(row["output"]).strip()

        # try extracting A/B/C/D from GT
        gt_letter = "X"
        for ch in ["A", "B", "C", "D"]:
            if ch in gt:
                gt_letter = ch
                break

        if pred == gt_letter:
            correct += 1

    acc = correct / total

    print(f"\nCyberMetric Results:")
    print(f"Total: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {acc:.4f}")


if __name__ == "__main__":
    evaluate()
