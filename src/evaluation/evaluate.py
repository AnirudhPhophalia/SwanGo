import pandas as pd
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.inference.inference import predict


def evaluate():
    repo_root = Path(__file__).resolve().parents[2]

    data_path = repo_root / "data" / "raw" / "cti-mcq.tsv"
    output_path = repo_root / "outputs" / "predictions.csv"

    df = pd.read_csv(data_path, sep="\t")

    correct = 0
    total = len(df)

    results = []

    for _, row in df.iterrows():
        prompt = f"""You are given a cybersecurity MCQ.

Question: {row['Question']}

Options:
A) {row['Option A']}
B) {row['Option B']}
C) {row['Option C']}
D) {row['Option D']}

Answer:
"""

        pred = predict(prompt)
        gt = row["GT"].strip()

        if pred not in ["A", "B", "C", "D"]:
            pred = "X"

        if pred == gt:
            correct += 1

        results.append({
            "question": row["Question"],
            "gt": gt,
            "pred": pred,
            "correct": pred == gt
        })

    accuracy = correct / total

    print(f"\nTotal Questions: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.4f}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_path, index=False)

    print(f"\nSaved predictions to: {output_path}")


if __name__ == "__main__":
    evaluate()
