import pandas as pd

train_path = "CyberMetricData/raw/train-00000-of-00001-bc9349bb8e74169f.parquet"
val_path = "CyberMetricData/raw/validation-00000-of-00001-3fc6fb4f8b0b716b.parquet"

df_train = pd.read_parquet(train_path)
df_val = pd.read_parquet(val_path)

print("TRAIN SAMPLE:")
print(df_train.head())

print("\nCOLUMNS:")
print(df_train.columns)

print("\nVALIDATION SAMPLE:")
print(df_val.head())
