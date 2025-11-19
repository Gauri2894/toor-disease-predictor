import pandas as pd

df = pd.read_csv("toor_dataset_maharashtra.csv")

print("\n===== UNIQUE CROP NAMES =====")
print(df["Crop Name"].unique())

print("\n===== UNIQUE STAGES =====")
print(df["Stage"].unique())

print("\n===== UNIQUE DISEASES =====")
print(df["Disease"].unique())
