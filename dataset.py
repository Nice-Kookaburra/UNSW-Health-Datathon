import pandas as pd

df = pd.read_csv("final_wide.csv")

print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head().to_string())

print("\nMissing values:")
print(df.isna().sum())

print("\nUnique values per column:")
print(df.nunique())