# D:\Payal Ma'am\SwanGo\src\data\load_dataset.py
import pandas as pd

def load_cti_dataset(path):
    df = pd.read_csv(path, sep="\t")

    # Keep required columns
    df = df[["Question", "Option A", "Option B", "Option C", "Option D", "GT"]]

    return df


if __name__ == "__main__":
    df = load_cti_dataset("E:/slmCyber/data/raw/cti-mcq.tsv")
    print(df.head())
