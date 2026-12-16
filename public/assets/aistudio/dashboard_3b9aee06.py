"""
dashboard.py
-------------
Streamlit dashboard for the breast cancer diagnosis prediction project.
Shows model comparison charts and lets a user input feature values (or pick
a random test patient) to get a live prediction from the saved model.

Run with: streamlit run dashboard.py
"""

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer

st.set_page_config(page_title="Diagnosis Prediction Dashboard", page_icon="🩺", layout="wide")

st.title("🩺 Breast Cancer Diagnosis — Predictive Analytics Dashboard")
st.caption("Cognevance AI/ML Internship — Level 3: Predictive Analytics & Model Deployment")


@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model.joblib")
    scaler = joblib.load("scaler.joblib")
    with open("feature_names.json") as f:
        feature_names = json.load(f)
    with open("target_names.json") as f:
        target_names = json.load(f)
    return model, scaler, feature_names, target_names


@st.cache_data
def load_comparison():
    return pd.read_csv("model_comparison.csv")


@st.cache_data
def load_dataset():
    data = load_breast_cancer(as_frame=True)
    return data.data, data.target, data.target_names


model, scaler, feature_names, target_names = load_artifacts()
comparison_df = load_comparison()
X_full, y_full, target_names_arr = load_dataset()

tab1, tab2 = st.tabs(["📊 Model Comparison", "🔮 Live Prediction"])

with tab1:
    st.subheader("Model Performance Comparison")
    st.dataframe(comparison_df, use_container_width=True)

    metric_to_plot = st.selectbox(
        "Metric to visualize", ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    )
    st.bar_chart(comparison_df.set_index("model")[metric_to_plot])

    best_model_name = comparison_df.sort_values("f1_score", ascending=False).iloc[0]["model"]
    st.success(f"Best model (by F1 score): **{best_model_name}**")

with tab2:
    st.subheader("Try a Prediction")
    st.write(
        "Pick a random patient sample from the dataset, or manually adjust "
        "feature values, then run the prediction."
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        if st.button("🎲 Load random patient sample"):
            idx = np.random.randint(0, len(X_full))
            st.session_state["sample_idx"] = idx
            st.session_state["sample_values"] = X_full.iloc[idx].to_dict()
            st.session_state["true_label"] = target_names_arr[y_full.iloc[idx]]

    if "sample_values" in st.session_state:
        st.info(f"Loaded sample #{st.session_state['sample_idx']} — true label: **{st.session_state['true_label']}**")

    with col2:
        st.write("Feature values (editable):")
        input_values = {}
        default_values = st.session_state.get("sample_values", {name: float(X_full[name].mean()) for name in feature_names})

        # Show a compact grid of number inputs
        cols = st.columns(3)
        for i, feature in enumerate(feature_names):
            with cols[i % 3]:
                input_values[feature] = st.number_input(
                    feature, value=float(default_values[feature]), format="%.5f", key=f"input_{feature}"
                )

    if st.button("Run Prediction", type="primary"):
        X_input = np.array([input_values[f] for f in feature_names]).reshape(1, -1)
        X_scaled = scaler.transform(X_input)
        pred_code = int(model.predict(X_scaled)[0])
        probs = model.predict_proba(X_scaled)[0]

        st.markdown("### Result")
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Predicted Diagnosis", target_names[pred_code].upper())
        with col_b:
            st.metric("Confidence", f"{max(probs) * 100:.2f}%")

        st.write("Class probabilities:")
        st.bar_chart(pd.Series({target_names[i]: p for i, p in enumerate(probs)}))
