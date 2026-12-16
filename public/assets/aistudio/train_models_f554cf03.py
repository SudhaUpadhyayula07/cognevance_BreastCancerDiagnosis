"""
train_models.py
----------------
Loads the Breast Cancer Wisconsin (Diagnostic) dataset, performs preprocessing
and feature scaling, trains and compares multiple ML models for malignant vs
benign tumor classification, and saves the best-performing model + scaler
for deployment.

Dataset: sklearn.datasets.load_breast_cancer
569 patient samples, 30 numeric features derived from digitized images of
fine needle aspirate (FNA) of breast masses (e.g. mean radius, mean texture,
mean concavity). Target: 0 = malignant, 1 = benign.
"""

import json

import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def load_data():
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = data.target
    feature_names = list(X.columns)
    target_names = list(data.target_names)  # ['malignant', 'benign']
    return X, y, feature_names, target_names


def train_and_compare():
    X, y, feature_names, target_names = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Feature scaling (helps Logistic Regression; harmless for tree models)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=200, eval_metric="logloss", random_state=42
        ),
    }

    results = []
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        probs = model.predict_proba(X_test_scaled)[:, 1]

        metrics = {
            "model": name,
            "accuracy": round(accuracy_score(y_test, preds), 4),
            "precision": round(precision_score(y_test, preds), 4),
            "recall": round(recall_score(y_test, preds), 4),
            "f1_score": round(f1_score(y_test, preds), 4),
            "roc_auc": round(roc_auc_score(y_test, probs), 4),
        }
        results.append(metrics)
        trained_models[name] = model

    results_df = pd.DataFrame(results).sort_values("f1_score", ascending=False)
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_model = trained_models[best_name]
    print(f"\nBest model selected: {best_name}")

    # Save artifacts for deployment
    joblib.dump(best_model, "best_model.joblib")
    joblib.dump(scaler, "scaler.joblib")

    with open("feature_names.json", "w") as f:
        json.dump(feature_names, f)

    with open("target_names.json", "w") as f:
        json.dump(target_names, f)

    results_df.to_csv("model_comparison.csv", index=False)

    return results_df, best_name


if __name__ == "__main__":
    train_and_compare()
