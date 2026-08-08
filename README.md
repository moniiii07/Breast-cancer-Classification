# Breast Cancer Classification

A machine learning project for classifying breast cancer cases using the Wisconsin Breast Cancer dataset. The project compares multiple classification algorithms and evaluates their performance using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices.

## Project Objective

The objective of this project is to develop and compare machine learning classification models for predicting breast cancer cases and identify the best-performing model based on evaluation metrics.

## Dataset

The project uses the Wisconsin Breast Cancer dataset.

### Dataset Details

* Total samples: 699
* Features: 10
* Target: Breast cancer diagnosis
* Training samples: 559
* Testing samples: 140

## Machine Learning Algorithms

The following classification algorithms were implemented and compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)

## Workflow

```text
Dataset
   ↓
Data Cleaning & Preprocessing
   ↓
Train-Test Split
   ↓
Model Training
   ↓
Prediction
   ↓
Performance Evaluation
   ↓
Model Comparison
   ↓
Best Model Selection
```

## Results

| Model               | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| ------------------- | -------: | --------: | -----: | -------: | ------: |
| Logistic Regression |   95.00% |    93.62% | 91.67% |   92.63% |  99.50% |
| Decision Tree       |   92.86% |    93.18% | 85.42% |   89.13% |  91.08% |
| Random Forest       |   95.00% |    91.84% | 93.75% |   92.78% |  99.07% |
| SVM                 |   95.71% |    93.75% | 93.75% |   93.75% |  98.96% |

## Best Model

Based on the ROC-AUC evaluation criterion, Logistic Regression was selected as the best model.

* ROC-AUC: 99.5%
* Accuracy: 95.0%

However, SVM achieved the highest classification accuracy among the tested models at 95.71%.

## Confusion Matrix

The project generates a confusion matrix to visualize correct and incorrect predictions made by the classification model.

The confusion matrix is available in:

`confusion_matrix.png`

## Project Structure

```text
Breast-cancer-Classification/
│
├── breast_cancer_wisconsin.csv
├── breast-cancer-wisconsin.data
├── breast-cancer-wisconsin.names
│
├── train_model.py
├── evaluate_model.py
├── check_data.py
├── convert.py
├── demo.py
│
├── breast_cancer_model.pkl
├── confusion_matrix.png
│
├── requirements.txt
└── .gitignore
```

## Technologies Used

* Python
* NumPy
* Pandas
* Scikit-learn
* Matplotlib
* Joblib

## Installation

Clone the repository:

```bash
git clone https://github.com/moniiii07/Breast-cancer-Classification.git
```

Move into the project directory:

```bash
cd Breast-cancer-Classification
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## How to Run

### Train the Models

```bash
python train_model.py
```

### Evaluate the Models

```bash
python evaluate_model.py
```

### Run the Demonstration

```bash
python demo.py
```

## Performance

The models achieved high classification performance on the test dataset.

The SVM model achieved the highest accuracy of 95.71%, while Logistic Regression achieved the highest ROC-AUC score of 99.5%.

## Disclaimer

This project is intended for educational and machine learning demonstration purposes only. It is not intended to be used as a medical diagnostic system.

