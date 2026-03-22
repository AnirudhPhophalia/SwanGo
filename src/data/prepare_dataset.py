import pandas as pd
import json
import os

def prepare_dataset(input_path, output_path):
    df = pd.read_csv(input_path, sep="\t")

    dataset = []

    for _, row in df.iterrows():
        prompt = f"""
You are given a cybersecurity MCQ.

Question: {row['Question']}

Options:
A) {row['Option A']}
B) {row['Option B']}
C) {row['Option C']}
D) {row['Option D']}

Answer:
"""

        dataset.append({
            "prompt": prompt,
            "answer": row["GT"].strip()
        })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(dataset, f, indent=2)

    print("Dataset saved:", output_path)


if __name__ == "__main__":
    prepare_dataset(
        "data/raw/cti-mcq.tsv",
        "data/processed/dataset.json"
    )
