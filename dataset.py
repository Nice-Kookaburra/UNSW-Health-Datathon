import pandas as pd

from config.settings import DATA_PATH

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head().to_string())

print("\nMissing values:")
print(df.isna().sum())

print("\nUnique values per column:")
print(df.nunique())
