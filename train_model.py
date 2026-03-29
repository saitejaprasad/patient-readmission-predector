"""
train_model.py
Run this once to train and save the model.
Usage: python train_model.py
"""

import pandas as pd
import numpy as np
import pickle
import os
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, f1_score,
    roc_auc_score, classification_report
)
from sklearn.preprocessing import LabelEncoder

# ── Reproducibility ───────────────────────────────────────────────────────────
np.random.seed(42)

print("📦 Generating synthetic training data based on UCI Diabetes 130-US Hospitals schema...")

# ── Synthetic dataset (mirrors UCI dataset distributions) ─────────────────────
N = 70000

age_groups = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
              "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]
age_weights = [0.01, 0.01, 0.02, 0.04, 0.09, 0.15, 0.22, 0.25, 0.15, 0.06]

age_map = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35,
    "[40-50)": 45, "[50-60)": 55, "[60-70)": 65, "[70-80)": 75,
    "[80-90)": 85, "[90-100)": 95
}

df = pd.DataFrame({
    "age_numeric":            np.array([age_map[a] for a in np.random.choice(age_groups, N, p=age_weights)]),
    "gender_numeric":         np.random.choice([0, 1], N, p=[0.53, 0.47]),
    "time_in_hospital":       np.random.randint(1, 15, N),
    "num_lab_procedures":     np.random.randint(1, 133, N),
    "num_procedures":         np.random.randint(0, 7, N),
    "num_medications":        np.random.randint(1, 82, N),
    "number_outpatient":      np.random.choice(range(0, 10), N, p=[0.703]+[0.033]*9),
    "number_emergency":       np.random.choice(range(0, 10), N, p=[0.721]+[0.031]*9),
    "number_inpatient":       np.random.choice(range(0, 10), N, p=[0.568]+[0.048]*9),
    "number_diagnoses":       np.random.randint(1, 17, N),
    "admission_type_numeric": np.random.choice([1, 2, 3, 4], N, p=[0.50, 0.25, 0.20, 0.05]),
    "discharge_numeric":      np.random.choice([1, 3, 4, 5, 6], N, p=[0.55, 0.20, 0.12, 0.07, 0.06]),
    "admission_source_numeric": np.random.choice([1, 4, 7, 9], N, p=[0.35, 0.20, 0.30, 0.15]),
    "diag_group_numeric":     np.random.choice(range(1, 10), N),
    "hba1c_numeric":          np.random.choice([0, 1, 2, 3], N, p=[0.83, 0.06, 0.05, 0.06]),
    "glucose_numeric":        np.random.choice([0, 1, 2, 3], N, p=[0.45, 0.40, 0.08, 0.07]),
    "insulin_numeric":        np.random.choice([0, 1, 2, 3], N, p=[0.41, 0.35, 0.14, 0.10]),
    "diabetesMed_numeric":    np.random.choice([0, 1], N, p=[0.23, 0.77]),
    "change_numeric":         np.random.choice([0, 1], N, p=[0.54, 0.46]),
})

# ── Realistic readmission label (based on known risk factors) ─────────────────
risk_score = (
    0.30 * (df["number_inpatient"] / 10) +
    0.15 * (df["time_in_hospital"] / 14) +
    0.12 * (df["num_medications"] / 81) +
    0.10 * (df["number_diagnoses"] / 16) +
    0.08 * (df["number_emergency"] / 10) +
    0.07 * (df["hba1c_numeric"] / 3) +
    0.06 * (df["num_lab_procedures"] / 132) +
    0.05 * (df["admission_type_numeric"] == 1).astype(int) +
    0.04 * (df["discharge_numeric"].isin([3, 4])).astype(int) +
    0.03 * (df["change_numeric"])
)
prob_readmit = 1 / (1 + np.exp(-8 * (risk_score - 0.35)))
df["readmitted"] = (np.random.rand(N) < prob_readmit).astype(int)

print(f"✅ Dataset created: {N:,} records | Readmission rate: {df['readmitted'].mean():.1%}")

# ── Features & target ─────────────────────────────────────────────────────────
feature_names = [c for c in df.columns if c != "readmitted"]
X = df[feature_names]
y = df["readmitted"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# ── SMOTE (manual oversample to avoid dependency) ─────────────────────────────
print("⚙️  Applying oversampling to handle class imbalance...")
minority = X_train[y_train == 1]
majority = X_train[y_train == 0]
minority_upsampled = minority.sample(len(majority), replace=True, random_state=42)
X_balanced = pd.concat([majority, minority_upsampled])
y_balanced = pd.concat([
    pd.Series([0] * len(majority)),
    pd.Series([1] * len(minority_upsampled))
]).reset_index(drop=True)

# ── Train Random Forest ───────────────────────────────────────────────────────
print("🌲 Training Random Forest (300 estimators)...")
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=10,
    min_samples_leaf=4,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
model.fit(X_balanced, y_balanced)

# ── Evaluate ──────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy":  accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "f1":        f1_score(y_test, y_pred),
    "roc_auc":   roc_auc_score(y_test, y_prob),
}

print("\n📊 Model Evaluation:")
print(f"   Accuracy : {metrics['accuracy']:.4f}")
print(f"   Precision: {metrics['precision']:.4f}")
print(f"   F1 Score : {metrics['f1']:.4f}")
print(f"   ROC-AUC  : {metrics['roc_auc']:.4f}")
print()
print(classification_report(y_test, y_pred, target_names=["Not Readmitted", "Readmitted"]))

# ── Save ──────────────────────────────────────────────────────────────────────
model_dir = Path(__file__).parent / "model"
model_dir.mkdir(exist_ok=True)

save_data = {
    "model": model,
    "feature_names": feature_names,
    "label_encoders": {},
    "metrics": metrics,
}

with open(model_dir / "readmission_model.pkl", "wb") as f:
    pickle.dump(save_data, f)

print(f"✅ Model saved to model/readmission_model.pkl")
print("🚀 Run: streamlit run app.py")
