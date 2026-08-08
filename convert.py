import pandas as pd

columns = [
    "Sample_code_number",
    "Clump_thickness",
    "Uniformity_of_cell_size",
    "Uniformity_of_cell_shape",
    "Marginal_adhesion",
    "Single_epithelial_cell_size",
    "Bare_nuclei",
    "Bland_chromatin",
    "Normal_nucleoli",
    "Mitoses",
    "Class"
]

df = pd.read_csv(
    "breast-cancer-wisconsin.data",
    header=None,
    names=columns
)

df.to_csv("breast_cancer_wisconsin.csv", index=False)

print("CSV created successfully!")
print("Shape:", df.shape)
print(df.head())
