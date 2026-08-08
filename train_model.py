import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# =========================
# 1. LOAD DATA
# =========================

df = pd.read_csv("breast_cancer_wisconsin.csv", na_values="?")

print("Dataset shape:", df.shape)


# =========================
# 2. REMOVE ID COLUMN
# =========================

X = df.drop(columns=["Sample_code_number", "Class"])

y = df["Class"].map({
    2: 0,   # Benign
    4: 1    # Malignant
})


# =========================
# 3. TRAIN / TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# =========================
# 4. PREPROCESSING
# =========================

preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# =========================
# 5. MODELS
# =========================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),
    "SVM": SVC(
        probability=True,
        random_state=42
    )
}


# =========================
# 6. TRAIN + EVALUATE
# =========================

results = {}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": auc,
        "Pipeline": pipeline
    }

    print("\n==============================")
    print(name)
    print("==============================")
    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(auc, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


# =========================
# 7. FIND BEST MODEL
# =========================

best_model_name = max(
    results,
    key=lambda x: results[x]["ROC-AUC"]
)

best_pipeline = results[best_model_name]["Pipeline"]

print("\n\n==============================")
print("BEST MODEL")
print("==============================")
print(best_model_name)

print(
    "ROC-AUC:",
    round(results[best_model_name]["ROC-AUC"], 4)
)


# =========================
# 8. SAVE MODEL
# =========================

joblib.dump(
    best_pipeline,
    "breast_cancer_model.pkl"
)

print("\nModel saved as:")
print("breast_cancer_model.pkl")