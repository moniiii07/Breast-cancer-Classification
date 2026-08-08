import pandas as pd

df = pd.read_csv("breast_cancer_wisconsin.csv")

print("Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nClass distribution:")
print(df["Class"].value_counts())

print("\nBasic statistics:")
print(df.describe())
