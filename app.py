import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from pathlib import Path

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Patient Readmission Risk Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Main background */
.stApp {
    background: #f0f4f8;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0f2027;
    border-right: 1px solid #1e3a4a;
}
section[data-testid="stSidebar"] * {
    color: #c8dde8 !important;
}
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stNumberInput label {
    color: #7fb3c8 !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Header */
.main-header {
    background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
    padding: 2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    color: white;
}
.main-header h1 {
    font-size: 1.9rem;
    font-weight: 700;
    margin: 0 0 0.3rem 0;
    color: white;
}
.main-header p {
    font-size: 0.95rem;
    color: #a8ccd8;
    margin: 0;
}

/* Risk card */
.risk-card {
    padding: 2rem;
    border-radius: 16px;
    text-align: center;
    margin-bottom: 1.5rem;
}
.risk-high {
    background: linear-gradient(135deg, #c0392b, #e74c3c);
    color: white;
}
.risk-medium {
    background: linear-gradient(135deg, #d35400, #e67e22);
    color: white;
}
.risk-low {
    background: linear-gradient(135deg, #1e8449, #27ae60);
    color: white;
}
.risk-card h2 {
    font-size: 3rem;
    font-weight: 700;
    margin: 0.5rem 0;
}
.risk-card h3 {
    font-size: 1.2rem;
    font-weight: 600;
    margin: 0;
    opacity: 0.9;
}
.risk-card p {
    font-size: 0.85rem;
    opacity: 0.8;
    margin-top: 0.5rem;
}

/* Metric cards */
.metric-card {
    background: white;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    border-left: 4px solid #2c5364;
    margin-bottom: 1rem;
}
.metric-card h4 {
    font-size: 0.75rem;
    color: #7f8c8d;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin: 0 0 0.3rem 0;
    font-weight: 600;
}
.metric-card p {
    font-size: 1.5rem;
    font-weight: 700;
    color: #0f2027;
    margin: 0;
    font-family: 'DM Mono', monospace;
}

/* Feature importance */
.feature-bar-container {
    background: white;
    border-radius: 12px;
    padding: 1.5rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    margin-bottom: 1rem;
}
.feature-row {
    display: flex;
    align-items: center;
    margin-bottom: 0.75rem;
    gap: 0.75rem;
}
.feature-label {
    font-size: 0.8rem;
    color: #2c3e50;
    width: 180px;
    flex-shrink: 0;
    font-weight: 500;
}
.feature-bar-bg {
    flex: 1;
    background: #ecf0f1;
    border-radius: 4px;
    height: 10px;
}
.feature-bar-fill {
    height: 10px;
    border-radius: 4px;
    background: linear-gradient(90deg, #2c5364, #3498db);
}
.feature-value {
    font-size: 0.75rem;
    color: #7f8c8d;
    width: 40px;
    text-align: right;
    font-family: 'DM Mono', monospace;
}

/* Recommendation box */
.rec-box {
    background: white;
    border-radius: 12px;
    padding: 1.5rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    border-top: 4px solid #2c5364;
}
.rec-box h4 {
    color: #0f2027;
    font-weight: 700;
    margin-bottom: 0.75rem;
}
.rec-item {
    display: flex;
    gap: 0.5rem;
    margin-bottom: 0.5rem;
    font-size: 0.88rem;
    color: #2c3e50;
    align-items: flex-start;
}

/* Info section */
.info-box {
    background: #e8f4f8;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    border-left: 3px solid #2c5364;
    font-size: 0.82rem;
    color: #2c3e50;
    margin-bottom: 1rem;
}

/* Section label */
.section-label {
    font-size: 0.7rem;
    font-weight: 700;
    color: #7fb3c8;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    padding: 0.5rem 0 0.2rem 0;
    border-top: 1px solid #1e3a4a;
    margin-top: 0.5rem;
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model" / "readmission_model.pkl"
    with open(model_path, "rb") as f:
        return pickle.load(f)

model_data = load_model()
model = model_data["model"]
feature_names = model_data["feature_names"]
label_encoders = model_data["label_encoders"]
model_metrics = model_data["metrics"]


# ── Sidebar — Patient Inputs ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 Patient Profile")
    st.markdown("Enter patient details to predict 30-day readmission risk.")

    st.markdown('<div class="section-label">Demographics</div>', unsafe_allow_html=True)
    age = st.selectbox("Age Group", [
        "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
        "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"
    ], index=6)
    gender = st.selectbox("Gender", ["Male", "Female"])

    st.markdown('<div class="section-label">Admission Details</div>', unsafe_allow_html=True)
    admission_type = st.selectbox("Admission Type", ["Emergency", "Urgent", "Elective", "Other"])
    admission_source = st.selectbox("Admission Source", [
        "Emergency Room", "Physician Referral", "Transfer from Hospital", "Other"
    ])
    discharge_disposition = st.selectbox("Discharge To", [
        "Home", "SNF/Long-Term Care", "Rehab Facility", "Another Hospital", "Home with Health Service"
    ])

    st.markdown('<div class="section-label">Clinical Metrics</div>', unsafe_allow_html=True)
    time_in_hospital = st.slider("Length of Stay (days)", 1, 14, 4)
    num_lab_procedures = st.slider("Lab Procedures", 1, 132, 43)
    num_procedures = st.slider("Non-Lab Procedures", 0, 6, 1)
    num_medications = st.slider("Medications Count", 1, 81, 15)
    num_outpatient = st.slider("Outpatient Visits (prior year)", 0, 42, 0)
    num_emergency = st.slider("ER Visits (prior year)", 0, 76, 0)
    num_inpatient = st.slider("Inpatient Visits (prior year)", 0, 21, 0)

    st.markdown('<div class="section-label">Diagnoses & Labs</div>', unsafe_allow_html=True)
    number_diagnoses = st.slider("Number of Diagnoses", 1, 16, 7)
    primary_diagnosis = st.selectbox("Primary Diagnosis Group", [
        "Circulatory", "Respiratory", "Digestive", "Diabetes",
        "Injury", "Musculoskeletal", "Genitourinary", "Neoplasms", "Other"
    ])
    hba1c = st.selectbox("HbA1c Result", [">8 (High)", ">7 (Moderate)", "Normal", "Not Tested"])
    glucose_serum = st.selectbox("Glucose Serum Test", [">300", ">200", "Normal", "Not Tested"])

    st.markdown('<div class="section-label">Diabetes Medications</div>', unsafe_allow_html=True)
    insulin = st.selectbox("Insulin", ["No", "Steady", "Up", "Down"])
    diabetesMed = st.selectbox("On Diabetes Medication", ["Yes", "No"])
    change = st.selectbox("Medication Change During Visit", ["Ch (Changed)", "No"])


# ── Build feature vector ──────────────────────────────────────────────────────
def encode(val, mapping, default=0):
    return mapping.get(val, default)

input_dict = {
    "time_in_hospital": time_in_hospital,
    "num_lab_procedures": num_lab_procedures,
    "num_procedures": num_procedures,
    "num_medications": num_medications,
    "number_outpatient": num_outpatient,
    "number_emergency": num_emergency,
    "number_inpatient": num_inpatient,
    "number_diagnoses": number_diagnoses,
    "age_numeric": encode(age, {
        "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35,
        "[40-50)": 45, "[50-60)": 55, "[60-70)": 65, "[70-80)": 75,
        "[80-90)": 85, "[90-100)": 95
    }),
    "gender_numeric": 1 if gender == "Male" else 0,
    "admission_type_numeric": encode(admission_type, {"Emergency": 1, "Urgent": 2, "Elective": 3, "Other": 4}),
    "discharge_numeric": encode(discharge_disposition, {
        "Home": 1, "SNF/Long-Term Care": 3, "Rehab Facility": 4,
        "Another Hospital": 5, "Home with Health Service": 6
    }),
    "admission_source_numeric": encode(admission_source, {
        "Emergency Room": 7, "Physician Referral": 1,
        "Transfer from Hospital": 4, "Other": 9
    }),
    "diag_group_numeric": encode(primary_diagnosis, {
        "Circulatory": 1, "Respiratory": 2, "Digestive": 3, "Diabetes": 4,
        "Injury": 5, "Musculoskeletal": 6, "Genitourinary": 7, "Neoplasms": 8, "Other": 9
    }),
    "hba1c_numeric": encode(hba1c, {">8 (High)": 3, ">7 (Moderate)": 2, "Normal": 1, "Not Tested": 0}),
    "glucose_numeric": encode(glucose_serum, {">300": 3, ">200": 2, "Normal": 1, "Not Tested": 0}),
    "insulin_numeric": encode(insulin, {"No": 0, "Steady": 1, "Up": 2, "Down": 3}),
    "diabetesMed_numeric": 1 if diabetesMed == "Yes" else 0,
    "change_numeric": 1 if change == "Ch (Changed)" else 0,
}

input_df = pd.DataFrame([input_dict])[feature_names]

# Predict
prob = model.predict_proba(input_df)[0][1]
prediction = model.predict(input_df)[0]
risk_pct = round(prob * 100, 1)

# Risk level
if prob >= 0.55:
    risk_level = "HIGH RISK"
    risk_class = "risk-high"
    risk_emoji = "🔴"
    risk_desc = "Patient is likely to be readmitted within 30 days. Immediate care planning recommended."
elif prob >= 0.35:
    risk_level = "MODERATE RISK"
    risk_class = "risk-medium"
    risk_emoji = "🟡"
    risk_desc = "Moderate readmission risk. Follow-up care and monitoring advised."
else:
    risk_level = "LOW RISK"
    risk_class = "risk-low"
    risk_emoji = "🟢"
    risk_desc = "Low readmission risk. Standard discharge protocols apply."


# ── Main Layout ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🏥 Patient Readmission Risk Predictor</h1>
    <p>ML-powered 30-day readmission risk assessment using Random Forest · Trained on 70,000+ diabetic patient records (UCI Dataset)</p>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([1, 1.6], gap="large")

with col1:
    # Risk card
    st.markdown(f"""
    <div class="risk-card {risk_class}">
        <p style="font-size:0.85rem; opacity:0.85; margin:0;">{risk_emoji} READMISSION RISK SCORE</p>
        <h2>{risk_pct}%</h2>
        <h3>{risk_level}</h3>
        <p>{risk_desc}</p>
    </div>
    """, unsafe_allow_html=True)

    # Model performance metrics
    st.markdown("#### <div style='color:#2c3e50;'> 📊 Model Performance</div>", unsafe_allow_html=True)
    mc1, mc2 = st.columns(2)
    with mc1:
        st.markdown(f"""
        <div class="metric-card">
            <h4>Accuracy</h4>
            <p>{model_metrics['accuracy']:.1%}</p>
        </div>
        <div class="metric-card">
            <h4>Precision</h4>
            <p>{model_metrics['precision']:.1%}</p>
        </div>
        """, unsafe_allow_html=True)
    with mc2:
        st.markdown(f"""
        <div class="metric-card">
            <h4>F1 Score</h4>
            <p>{model_metrics['f1']:.2f}</p>
        </div>
        <div class="metric-card">
            <h4>ROC-AUC</h4>
            <p>{model_metrics['roc_auc']:.2f}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <strong>ℹ️ About this model</strong><br>
        Trained with Random Forest (300 estimators) + SMOTE oversampling to handle class imbalance.
        Features include clinical, demographic, and medication variables from the UCI Diabetes 130-US Hospitals dataset.
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("#### <div style='color:#2c3e50;'> 🔍 Top Predictive Factors</div>", unsafe_allow_html=True)

    importances = model.feature_importances_
    feat_imp = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:10]
    max_imp = feat_imp[0][1]

    readable = {
        "num_inpatient": "Prior Inpatient Visits",
        "num_lab_procedures": "Lab Procedures",
        "num_medications": "Medications Count",
        "time_in_hospital": "Length of Stay",
        "number_diagnoses": "Number of Diagnoses",
        "num_emergency": "Prior ER Visits",
        "number_outpatient": "Prior Outpatient Visits",
        "age_numeric": "Patient Age",
        "num_procedures": "Non-Lab Procedures",
        "discharge_numeric": "Discharge Disposition",
        "diag_group_numeric": "Primary Diagnosis",
        "hba1c_numeric": "HbA1c Level",
        "glucose_numeric": "Glucose Serum Test",
        "insulin_numeric": "Insulin Usage",
        "admission_type_numeric": "Admission Type",
        "diabetesMed_numeric": "Diabetes Medication",
        "change_numeric": "Medication Change",
        "gender_numeric": "Gender",
        "admission_source_numeric": "Admission Source",
    }

    bars_html = '<div class="feature-bar-container"><h4 style="margin:0 0 1rem 0; color:#0f2027; font-size:0.9rem; font-weight:700;">Feature Importance (Top 10)</h4>'
    for feat, imp in feat_imp:
        label = readable.get(feat, feat.replace("_", " ").title())
        width_pct = round((imp / max_imp) * 100)
        bars_html += f"""
        <div class="feature-row">
            <span class="feature-label">{label}</span>
            <div class="feature-bar-bg">
                <div class="feature-bar-fill" style="width:{width_pct}%"></div>
            </div>
            <span class="feature-value">{imp:.3f}</span>
        </div>"""
    bars_html += "</div>"
    st.markdown(bars_html, unsafe_allow_html=True)

    # Recommendations
    st.markdown("#### <div style='color:#2c3e50;'> 💡 Clinical Recommendations</div>", unsafe_allow_html=True)
    if prob >= 0.55:
        recs = [
            "Schedule follow-up appointment within 7 days of discharge",
            "Conduct medication reconciliation before discharge",
            "Arrange home health visit or transitional care support",
            "Educate patient on warning signs requiring ER visit",
            "Coordinate with primary care physician immediately",
        ]
    elif prob >= 0.35:
        recs = [
            "Schedule follow-up within 14 days of discharge",
            "Review and optimize current medication regimen",
            "Provide patient education on chronic disease management",
            "Consider outpatient monitoring program enrollment",
        ]
    else:
        recs = [
            "Standard discharge protocols apply",
            "Provide written discharge instructions",
            "Schedule routine follow-up within 30 days",
        ]

    recs_html = '<div class="rec-box"><h4>Recommended Actions</h4>'
    for r in recs:
        recs_html += f'<div class="rec-item"><span>→</span><span>{r}</span></div>'
    recs_html += "</div>"
    st.markdown(recs_html, unsafe_allow_html=True)

# ── Patient Summary ───────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### <div style='color:#2c3e50;'> 📋 Current Patient Summary</div>", unsafe_allow_html=True)

s1, s2, s3, s4, s5, s6 = st.columns(6)

s1.markdown(f"<div style='color:#2c3e50;'>Age Group: {age}</div>", unsafe_allow_html=True)
s2.markdown(f"<div style='color:#2c3e50;'>LOS (days): {time_in_hospital}</div>", unsafe_allow_html=True)
s3.markdown(f"<div style='color:#2c3e50;'>Medications: {num_medications}</div>", unsafe_allow_html=True)
s4.markdown(f"<div style='color:#2c3e50;'>Diagnoses: {number_diagnoses}</div>", unsafe_allow_html=True)
s5.markdown(f"<div style='color:#2c3e50;'>Prior Inpatient: {num_inpatient}</div>", unsafe_allow_html=True)
s6.markdown(f"<div style='color:#2c3e50;'>Lab Procedures: {num_lab_procedures}</div>", unsafe_allow_html=True)



# s1, s2, s3, s4, s5, s6 = st.columns(6)

# s1.metric("Age Group", age)
# s2.metric("LOS (days)", time_in_hospital)
# s3.metric("Medications", num_medications)
# s4.metric("Diagnoses", number_diagnoses)
# s5.metric("Prior Inpatient", num_inpatient)
# s6.metric("Lab Procedures", num_lab_procedures)


st.markdown("""
<div style="text-align:center; margin-top:2rem; color:#95a5a6; font-size:0.75rem;">
    Built by Saiteja Prasad Sunkara · M.S. Information Science & Technology, Missouri S&T 2025 ·
    <a href="https://www.sunkarasaitejaprasad.com/" style="color:#2c5364;">Portfolio</a> ·
    Dataset: UCI Diabetes 130-US Hospitals (1999–2008)
</div>
""", unsafe_allow_html=True)
