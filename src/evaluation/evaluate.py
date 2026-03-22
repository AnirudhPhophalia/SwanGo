import pandas as pd
from src.inference.inference import predict

def evaluate():
    df = pd.read_csv("E:/slmCyber/data/raw/cti-mcq.tsv", sep="\t")

    correct = 0

    results = []

    for _, row in df.iterrows():
        prompt = f"""
Question: {row['Question']}

Options:
A) {row['Option A']}
B) {row['Option B']}
C) {row['Option C']}
D) {row['Option D']}

Answer:
"""

        output = predict(prompt)
        pred = output[-1]  # last char

        is_correct = pred == row["GT"]

        if is_correct:
            correct += 1

        results.append({
            "question": row["Question"],
            "gt": row["GT"],
            "pred": pred
        })

    accuracy = correct / len(df)
    print("Accuracy:", accuracy)

    pd.DataFrame(results).to_csv("outputs/predictions.csv", index=False)


if __name__ == "__main__":
    evaluate()
