# Predictive Analytics & AI Model Deployment — Breast Cancer Diagnosis Prediction

A complete ML pipeline — data preprocessing, multi-model training and comparison, deployment as a REST API, and an interactive prediction dashboard — built for the Cognevance Technologies AI/ML internship, Level 3 (Advanced).

## Overview

This project predicts whether a breast tumor is **malignant** or **benign** from 30 numeric features derived from digitized images of a fine needle aspirate (FNA) of a breast mass — a classic, well-validated healthcare classification problem (Breast Cancer Wisconsin Diagnostic Dataset).

## Tech Stack

- **scikit-learn** — Logistic Regression, Random Forest, preprocessing, metrics
- **XGBoost** — gradient-boosted trees
- **FastAPI** + **Uvicorn** — model deployment as a REST API
- **Streamlit** — interactive dashboard for predictions and model comparison
- **joblib** — model/scaler persistence

## Project Structure

```
predictive_project/
├── train_models.py         # Data loading, preprocessing, training, comparison
├── api.py                    # FastAPI deployment (/predict endpoint)
├── dashboard.py              # Streamlit dashboard (comparison + live prediction)
├── best_model.joblib         # Saved best-performing trained model
├── scaler.joblib              # Saved StandardScaler (needed to transform new inputs)
├── feature_names.json        # Ordered list of the 30 input features
├── target_names.json         # Class labels: ['malignant', 'benign']
├── model_comparison.csv      # Saved metrics table for all trained models
├── requirements.txt
└── README.md
```

## Pipeline Architecture

```
Raw data (sklearn breast cancer dataset, 569 samples × 30 features)
        ↓
Train/test split (80/20, stratified)
        ↓
Feature scaling (StandardScaler)
        ↓
Train 3 models: Logistic Regression, Random Forest, XGBoost
        ↓
Compare on accuracy, precision, recall, F1, ROC-AUC
        ↓
Save best model + scaler (joblib)
        ↓
   ┌────────────┴────────────┐
   ↓                         ↓
FastAPI /predict        Streamlit dashboard
(programmatic access)   (visual comparison + interactive prediction)
```

## Results (Actual Run)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.9825** | 0.9861 | 0.9861 | **0.9861** | 0.9954 |
| XGBoost | 0.9561 | 0.9467 | 0.9861 | 0.9660 | 0.9934 |
| Random Forest | 0.9561 | 0.9589 | 0.9722 | 0.9655 | 0.9932 |

**Logistic Regression** was selected as the best model (highest F1 score), despite being the simplest of the three — a good example of why model comparison matters rather than assuming the more complex model wins.

## How to Run

### 1. Train the models
```bash
pip install -r requirements.txt
python train_models.py
```
This prints the comparison table and saves `best_model.joblib`, `scaler.joblib`, and supporting files.

### 2. Run the API
```bash
uvicorn api:app --reload
```
Visit `http://127.0.0.1:8000/docs` for interactive Swagger UI to test `/predict` directly in the browser.

Example request body (30 features, in the exact order from `feature_names.json`):
```json
{
  "features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]
}
```
Example response:
```json
{
  "prediction": "malignant",
  "prediction_code": 0,
  "confidence": 1.0,
  "class_probabilities": {"malignant": 1.0, "benign": 0.0}
}
```

### 3. Run the dashboard
```bash
streamlit run dashboard.py
```
Two tabs:
- **Model Comparison** — bar charts of accuracy/precision/recall/F1/ROC-AUC across all 3 models
- **Live Prediction** — load a random real patient sample (or edit feature values manually) and get an instant prediction with confidence

## Notes on Methodology

- **Why these 3 models?** Logistic Regression (simple, interpretable baseline), Random Forest (bagging ensemble, handles non-linearity), XGBoost (boosting ensemble, typically strong on tabular data). Comparing all three demonstrates the model-selection process rather than assuming one algorithm is automatically best.
- **Why StandardScaler?** Logistic Regression is sensitive to feature scale; scaling doesn't hurt the tree-based models, so applying it uniformly keeps the pipeline simple and fair across models.
- **Stratified split** ensures both malignant and benign classes are proportionally represented in train and test sets, important since medical datasets are often imbalanced.

## Limitations & Possible Extensions

- Dataset is a well-known benchmark (569 samples) — a production system would need a much larger, hospital-sourced dataset and clinical validation before real-world use.
- No hyperparameter tuning (GridSearch/Optuna) was applied — models used reasonable defaults; tuning could likely improve XGBoost and Random Forest further.
- Could be extended with SHAP/feature-importance explanations for clinical interpretability, and containerized (Docker) for cloud deployment.

## Screenshots / Demo

*(Add screenshots of the FastAPI Swagger docs page and the Streamlit dashboard here after running locally.)*

## Author

Sudha Upadhyayula — B.Tech (Honours) AI & ML, SRK Institute of Technology, Vijayawada.
Built as part of the Cognevance Technologies AI/ML Internship (Level 3).
