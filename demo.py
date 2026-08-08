import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score



# 1. LOAD DATA


df = pd.read_csv(
    "breast_cancer_wisconsin.csv",
    na_values="?"
)

X = df.drop(columns=["Sample_code_number", "Class"])

y = df["Class"].map({
    2: 0,   # Benign
    4: 1    # Malignant
})


# 2. SAME TEST SPLIT USED DURING TRAINING


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



# 3. LOAD TRAINED MODEL


model = joblib.load("breast_cancer_model.pkl")



# 4. EVALUATE MODEL


y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)


print("\n" + "=" * 50)
print("       BREAST CANCER PREDICTION MODEL")
print("=" * 50)

print("\nModel: Logistic Regression")
print("Dataset: Breast Cancer Wisconsin (Original)")
print("Test samples:", len(X_test))

print("\nPerformance")
print("-" * 30)
print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"ROC-AUC  : {roc_auc:.3f}")

print("\nClassification Report")
print("-" * 30)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Benign", "Malignant"]
    )
)



# 5. USER PREDICTION


print("\n" + "=" * 50)
print("          NEW CASE PREDICTION")
print("=" * 50)

print("\nEnter the following 9 cell measurements:")
print("(Values should be between 1 and 10)\n")

features = [
    "Clump thickness",
    "Uniformity of cell size",
    "Uniformity of cell shape",
    "Marginal adhesion",
    "Single epithelial cell size",
    "Bare nuclei",
    "Bland chromatin",
    "Normal nucleoli",
    "Mitoses"
]

values = []

for feature in features:

    while True:
        try:
            value = float(input(f"{feature}: "))

            if 1 <= value <= 10:
                values.append(value)
                break
            else:
                print("Please enter a value between 1 and 10.")

        except ValueError:
            print("Please enter a valid number.")


new_case = pd.DataFrame(
    [values],
    columns=X.columns
)



# 6. PREDICTION


prediction = model.predict(new_case)[0]
probability = model.predict_proba(new_case)[0]

benign_probability = probability[0] * 100
malignant_probability = probability[1] * 100


print("\n" + "=" * 50)
print("              PREDICTION")
print("=" * 50)

if prediction == 0:
    print("\nPrediction: BENIGN")
else:
    print("\nPrediction: MALIGNANT")

print(f"\nBenign probability   : {benign_probability:.2f}%")
print(f"Malignant probability: {malignant_probability:.2f}%")

print("\nNote: This is an ML prediction")
print("and is NOT a medical diagnosis.")

print("=" * 50) 