# =============================================================================
#  Credit Scoring Model — Streamlit Web Application
#  Frontend only — ML logic, preprocessing, and feature engineering are
#  identical to 02_pipeline.py and are NOT modified here.
# =============================================================================

import os, json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Credit Scoring Model",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---- Base ---- */
[data-testid="stAppViewContainer"] { background: #f0f4f8; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#1e3a5f 0%,#162d4a 100%); }
[data-testid="stSidebar"] * { color: #e2eaf4 !important; }
[data-testid="stSidebar"] hr { border-color: #2e5c8a44; }

/* ---- Cards ---- */
.card {
    background: #ffffff;
    border-radius: 14px;
    padding: 24px 28px;
    box-shadow: 0 2px 12px rgba(30,58,95,.08);
    margin-bottom: 18px;
}
.card-blue  { border-left: 5px solid #2563eb; }
.card-green { border-left: 5px solid #16a34a; }
.card-red   { border-left: 5px solid #dc2626; }
.card-amber { border-left: 5px solid #d97706; }
.card-teal  { border-left: 5px solid #0f766e; }

/* ---- Section headings ---- */
.section-title {
    font-size: 1.15rem; font-weight: 700;
    color: #1e3a5f; margin-bottom: 14px;
    display: flex; align-items: center; gap: 8px;
}

/* ---- Page title ---- */
.page-title {
    background: linear-gradient(135deg,#1e3a5f 0%,#2e5c8a 100%);
    color: white; border-radius: 16px;
    padding: 32px 36px; margin-bottom: 24px;
}
.page-title h1 { color:white !important; margin:0; font-size:2.1rem; }
.page-title p  { color:#b8d0e8; margin:6px 0 0; font-size:1rem; }

/* ---- Metric pill ---- */
.metric-pill {
    display:inline-block; background:#e8f0fe;
    border-radius:20px; padding:4px 14px;
    font-size:.85rem; font-weight:600; color:#1e3a5f;
    margin:3px 4px;
}

/* ---- Result banners ---- */
.result-good {
    background: linear-gradient(135deg,#16a34a,#15803d);
    color:white; border-radius:14px; padding:28px 32px; text-align:center;
}
.result-bad {
    background: linear-gradient(135deg,#dc2626,#b91c1c);
    color:white; border-radius:14px; padding:28px 32px; text-align:center;
}
.result-title { font-size:1.7rem; font-weight:800; margin:0; }
.result-sub   { font-size:1rem; margin:6px 0 0; opacity:.88; }

/* ---- Probability bar ---- */
.prob-bar-bg {
    background:#e5e7eb; border-radius:8px; height:18px;
    overflow:hidden; margin:10px 0;
}
.prob-bar-fill {
    height:100%; border-radius:8px;
    transition: width .6s ease;
}

/* ---- Sidebar metric rows ---- */
.sb-metric {
    display:flex; justify-content:space-between;
    padding:6px 0; border-bottom:1px solid #2e5c8a33;
    font-size:.9rem;
}
.sb-metric-val { font-weight:700; color:#7dd3fc !important; }

/* ---- Input labels ---- */
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label { font-weight:600; color:#1e3a5f; font-size:.88rem; }

/* ---- Predict button ---- */
div.stButton > button {
    background: linear-gradient(135deg,#1e3a5f,#2563eb);
    color: white; border:none; border-radius:10px;
    padding: 14px 0; font-size:1.05rem; font-weight:700;
    width:100%; cursor:pointer; transition:.2s;
}
div.stButton > button:hover { opacity:.88; transform:translateY(-1px); }

/* ---- Tab styling ---- */
button[data-baseweb="tab"] { font-weight:600; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource(show_spinner="Loading models…")
def load_models():
    lr  = joblib.load(os.path.join(BASE, "model_logistic_regression.pkl"))
    dt  = joblib.load(os.path.join(BASE, "model_decision_tree.pkl"))
    rf  = joblib.load(os.path.join(BASE, "model_random_forest.pkl"))
    meta = joblib.load(os.path.join(BASE, "model_meta.pkl"))
    return {"Logistic Regression": lr, "Decision Tree": dt, "Random Forest": rf}, meta

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Identical feature engineering as 02_pipeline.py — NOT modified."""
    df = df.copy()
    df["monthly_income"]              = df["annual_income"] / 12
    df["debt_to_income_ratio"]        = (df["monthly_debt_payments"] / df["monthly_income"]).replace([np.inf, -np.inf], np.nan)
    df["loan_to_income_ratio"]        = (df["loan_amount"] / df["annual_income"]).replace([np.inf, -np.inf], np.nan)
    df["savings_to_loan_ratio"]       = df["savings_balance"] / (df["loan_amount"] + 1)
    df["total_available_funds"]       = df["savings_balance"].fillna(0) + df["checking_balance"].fillna(0)
    df["funds_to_loan_ratio"]         = df["total_available_funds"] / (df["loan_amount"] + 1)
    df["credit_lines_per_year_history"]= df["num_credit_lines"] / (df["credit_history_length_years"] + 1)
    df["delinquency_score"]           = (df["num_late_payments_2yrs"] * 1.0 +
                                         df["public_records_count"] * 2.0 +
                                         df["credit_inquiries_6m"] * 0.5)
    df["income_per_credit_line"]      = df["annual_income"] / (df["num_credit_lines"] + 1)
    df["is_high_utilization"]         = (df["credit_utilization_ratio"] > 0.7).astype(int)
    df["loan_term_years"]             = df["loan_term_months"] / 12
    return df

def risk_label(prob: float) -> str:
    if prob < 0.30: return "🟢 Very Low Risk"
    if prob < 0.50: return "🟡 Low Risk"
    if prob < 0.70: return "🟠 Moderate Risk"
    return "🔴 High Risk"

def risk_explanation(prob: float, pred: int) -> str:
    if pred == 0:
        if prob < 0.20:
            return "The applicant's financial profile is very strong. Low debt burden, consistent payment history, and solid income indicators suggest minimal credit risk."
        return "The applicant shows a generally healthy financial profile with manageable debt levels and adequate income relative to the loan request."
    else:
        if prob > 0.75:
            return "Several high-risk indicators are present: elevated debt-to-income ratio, poor payment history, or high credit utilization. Loan approval is not recommended without additional collateral or conditions."
        return "The applicant's profile shows elevated risk signals — particularly around debt obligations or credit history. A more detailed review or risk mitigation measures are advised."


# ── Sidebar ───────────────────────────────────────────────────────────────────
def render_sidebar(models, meta):
    with st.sidebar:
        st.markdown("## 🏦 Credit Scoring Model")
        st.markdown("*AI-powered credit risk assessment dashboard*")
        st.divider()

        # ── Project Overview
        st.markdown("### 📋 Project Overview")
        st.markdown("""
This application evaluates the **creditworthiness** of loan applicants using
supervised machine learning. It analyses 20+ financial attributes to predict
the likelihood of default.
        """)
        st.divider()

        # ── Algorithms
        st.markdown("### 🤖 Algorithms Used")
        for algo, icon in [("Logistic Regression","📈"),("Decision Tree","🌳"),("Random Forest","🌲")]:
            st.markdown(f"{icon} **{algo}**")
        st.divider()

        # ── Dataset Info
        st.markdown("### 📊 Dataset Information")
        for label, val in [("Total Records","8,000"),("Default Rate","~29.8%"),
                            ("Train Split","70% (5,600)"),("Test Split","30% (2,400)"),
                            ("Raw Features","21"),("Engineered Features","11")]:
            st.markdown(f'<div class="sb-metric"><span>{label}</span><span class="sb-metric-val">{val}</span></div>', unsafe_allow_html=True)
        st.divider()

        # ── Model Performance
        st.markdown("### 🏆 Model Performance")
        metrics_map = meta["metrics"]
        metric_labels = {"accuracy":"Accuracy","precision":"Precision",
                         "recall":"Recall","f1_score":"F1-Score","roc_auc":"ROC-AUC"}
        selected_model_sb = st.selectbox("View metrics for:", list(metrics_map.keys()), key="sb_model")
        m = metrics_map[selected_model_sb]
        for key, label in metric_labels.items():
            val = m[key]
            bar = int(val * 16)
            filled = "█" * bar
            empty  = "░" * (16 - bar)
            st.markdown(f'<div class="sb-metric"><span>{label}</span><span class="sb-metric-val">{val:.3f}</span></div>', unsafe_allow_html=True)
        st.divider()

        st.markdown("### ⚙️ Preprocessing Steps")
        for step in ["Median imputation (numeric)","Mode imputation (categorical)",
                     "One-hot encoding","StandardScaler normalization","70/30 stratified split"]:
            st.markdown(f"✔ {step}")

        st.divider()
        st.caption("Built with Streamlit · scikit-learn · pandas · matplotlib")


# ── Main Page ─────────────────────────────────────────────────────────────────
def render_main(models, meta):

    # ── Hero banner
    st.markdown("""
    <div class="page-title">
        <h1>🏦 Credit Scoring Model</h1>
        <p>Enter the applicant's financial details below to assess creditworthiness
        using machine learning. The system evaluates 20+ features across income,
        debt, payment history, and credit behavior to predict default probability.</p>
    </div>
    """, unsafe_allow_html=True)

    tabs = st.tabs(["🔍 Credit Assessment", "📊 Model Analytics", "📈 Feature Insights"])

    # ════════════════════════════════════════════════════════════════════
    #  TAB 1 — Input form + Prediction
    # ════════════════════════════════════════════════════════════════════
    with tabs[0]:

        # Model selector
        st.markdown('<div class="card card-blue">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🤖 Select Prediction Model</div>', unsafe_allow_html=True)
        model_choice = st.selectbox("", list(models.keys()), label_visibility="collapsed")
        m = meta["metrics"][model_choice]
        cols = st.columns(5)
        for col, (k, label) in zip(cols, [("accuracy","Accuracy"),("precision","Precision"),
                                           ("recall","Recall"),("f1_score","F1"),("roc_auc","ROC-AUC")]):
            col.metric(label, f"{m[k]:.3f}")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("---")

        # ── Input Section
        st.markdown('<div class="section-title">📝 Applicant Financial Profile</div>', unsafe_allow_html=True)

        # Row 1 — Personal & Income
        st.markdown('<div class="card card-teal">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">👤 Personal & Income Information</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        age                    = c1.number_input("Age",                    min_value=18, max_value=90,   value=35,      step=1)
        annual_income          = c2.number_input("Annual Income (₹/$)",    min_value=0,  max_value=500000, value=60000,  step=1000)
        employment_length      = c3.number_input("Employment Length (yrs)",min_value=0.0,max_value=45.0, value=5.0,    step=0.5)
        marital_status         = c4.selectbox("Marital Status",  ["single","married","divorced"])
        c5, c6, c7, c8 = st.columns(4)
        education_level        = c5.selectbox("Education Level", ["high_school","bachelor","master","phd","other"])
        job_type               = c6.selectbox("Job Type",        ["skilled","unskilled","management","self_employed","unemployed"])
        housing_status         = c7.selectbox("Housing Status",  ["own","rent","mortgage"])
        credit_history_length  = c8.number_input("Credit History (yrs)",   min_value=0.0,max_value=55.0, value=8.0,   step=0.5)
        st.markdown('</div>', unsafe_allow_html=True)

        # Row 2 — Loan Details
        st.markdown('<div class="card card-blue">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">💳 Loan Details</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        loan_amount            = c1.number_input("Loan Amount (₹/$)",      min_value=500,  max_value=150000, value=15000, step=500)
        loan_term_months       = c2.selectbox("Loan Term (months)",         [12,24,36,48,60,72], index=2)
        loan_purpose           = c3.selectbox("Loan Purpose",
                                    ["debt_consolidation","home_improvement","car",
                                     "education","small_business","medical","vacation","other"])
        monthly_debt_payments  = c4.number_input("Monthly Debt Payments (₹/$)", min_value=0, max_value=20000, value=800, step=50)
        st.markdown('</div>', unsafe_allow_html=True)

        # Row 3 — Assets & Credit Lines
        st.markdown('<div class="card card-green">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🏦 Assets & Credit Lines</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        savings_balance        = c1.number_input("Savings Balance (₹/$)",  min_value=0,   max_value=300000, value=10000, step=500)
        checking_balance       = c2.number_input("Checking Balance (₹/$)", min_value=-5000,max_value=100000,value=3000,  step=100)
        existing_loans_count   = c3.number_input("Existing Loans",         min_value=0,   max_value=10,     value=1,     step=1)
        num_credit_lines       = c4.number_input("No. of Credit Lines",    min_value=0,   max_value=25,     value=4,     step=1)
        st.markdown('</div>', unsafe_allow_html=True)

        # Row 4 — Credit Behaviour
        st.markdown('<div class="card card-amber">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">⚠️ Credit Behaviour & History</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        credit_utilization     = c1.slider("Credit Utilization Ratio", 0.0, 1.0, 0.35, 0.01,
                                            help="% of available credit currently used (0 = 0%, 1 = 100%)")
        num_late_payments_2yrs = c2.number_input("Late Payments (last 2 yrs)", min_value=0, max_value=20, value=0, step=1)
        public_records_count   = c3.number_input("Public Records (bankruptcies etc.)", min_value=0, max_value=10, value=0, step=1)
        credit_inquiries_6m    = c4.number_input("Credit Inquiries (last 6 months)",   min_value=0, max_value=15, value=1, step=1)
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Predict Button
        st.markdown("<br>", unsafe_allow_html=True)
        predict_clicked = st.button("🔮 Predict Credit Risk", use_container_width=True)

        # ── Result
        if predict_clicked:
            raw_input = pd.DataFrame([{
                "age":                       age,
                "annual_income":             annual_income,
                "employment_length_years":   employment_length,
                "credit_history_length_years": credit_history_length,
                "existing_loans_count":      existing_loans_count,
                "num_credit_lines":          num_credit_lines,
                "loan_amount":               loan_amount,
                "loan_term_months":          loan_term_months,
                "savings_balance":           savings_balance,
                "checking_balance":          checking_balance,
                "monthly_debt_payments":     monthly_debt_payments,
                "loan_purpose":              loan_purpose,
                "housing_status":            housing_status,
                "job_type":                  job_type,
                "marital_status":            marital_status,
                "education_level":           education_level,
                "num_late_payments_2yrs":    num_late_payments_2yrs,
                "public_records_count":      public_records_count,
                "credit_inquiries_6m":       credit_inquiries_6m,
                "credit_utilization_ratio":  credit_utilization,
            }])

            # Apply identical feature engineering (not modified)
            input_engineered = engineer_features(raw_input)

            pipe = models[model_choice]
            prediction  = int(pipe.predict(input_engineered)[0])
            probability = float(pipe.predict_proba(input_engineered)[0][1])

            st.markdown("---")
            st.markdown("### 🎯 Prediction Result")

            left, right = st.columns([1.1, 1])

            # ── Verdict banner
            with left:
                if prediction == 0:
                    st.markdown(f"""
                    <div class="result-good">
                        <p class="result-title">✅ GOOD CREDIT — NO DEFAULT</p>
                        <p class="result-sub">This applicant is likely to repay the loan successfully.</p>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-bad">
                        <p class="result-title">❌ HIGH RISK — DEFAULT LIKELY</p>
                        <p class="result-sub">This applicant shows elevated risk of loan default.</p>
                    </div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # Probability bar
                bar_color = "#16a34a" if prediction == 0 else "#dc2626"
                no_default_pct = round((1 - probability) * 100, 1)
                default_pct    = round(probability * 100, 1)

                st.markdown(f"""
                <div class="card">
                    <div class="section-title">📊 Default Probability</div>
                    <div style="display:flex;justify-content:space-between;font-size:.9rem;color:#555;">
                        <span>No Default</span><span>Default</span>
                    </div>
                    <div class="prob-bar-bg">
                        <div class="prob-bar-fill" style="width:{default_pct}%;background:{bar_color};"></div>
                    </div>
                    <div style="display:flex;justify-content:space-between;font-weight:700;font-size:1rem;">
                        <span style="color:#16a34a;">{no_default_pct}%</span>
                        <span style="color:#dc2626;">{default_pct}%</span>
                    </div>
                    <br>
                    <div style="text-align:center;font-size:1.1rem;font-weight:600;">{risk_label(probability)}</div>
                </div>
                """, unsafe_allow_html=True)

            # ── Explanation & key metrics
            with right:
                st.markdown(f"""
                <div class="card card-{'green' if prediction==0 else 'red'}">
                    <div class="section-title">🧠 Explanation</div>
                    <p style="color:#444;line-height:1.7;">{risk_explanation(probability, prediction)}</p>
                </div>
                """, unsafe_allow_html=True)

                dti   = (monthly_debt_payments / (annual_income / 12 + 1e-9))
                lti   = loan_amount / (annual_income + 1e-9)
                delinq = num_late_payments_2yrs + public_records_count * 2 + credit_inquiries_6m * 0.5

                st.markdown(f"""
                <div class="card card-teal">
                    <div class="section-title">📐 Key Computed Ratios</div>
                    <div class="sb-metric">
                        <span>Debt-to-Income Ratio</span>
                        <span style="font-weight:700;color:{'#dc2626' if dti>0.43 else '#16a34a'};">{dti:.2f}</span>
                    </div>
                    <div class="sb-metric">
                        <span>Loan-to-Income Ratio</span>
                        <span style="font-weight:700;color:{'#dc2626' if lti>0.5 else '#16a34a'};">{lti:.2f}</span>
                    </div>
                    <div class="sb-metric">
                        <span>Credit Utilization</span>
                        <span style="font-weight:700;color:{'#dc2626' if credit_utilization>0.7 else '#16a34a'};">{credit_utilization:.0%}</span>
                    </div>
                    <div class="sb-metric">
                        <span>Delinquency Score</span>
                        <span style="font-weight:700;color:{'#dc2626' if delinq>3 else '#16a34a'};">{delinq:.1f}</span>
                    </div>
                    <div class="sb-metric" style="border:none;">
                        <span>Model Used</span>
                        <span style="font-weight:700;color:#1e3a5f;">{model_choice}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Streamlit success/warning
            if prediction == 0:
                st.success(f"✅ Prediction: **No Default** — Default probability is only **{default_pct}%**. This applicant is a strong candidate for loan approval.")
            else:
                st.warning(f"⚠️ Prediction: **Likely Default** — Default probability is **{default_pct}%**. Additional review or collateral recommended before approval.")

    # ════════════════════════════════════════════════════════════════════
    #  TAB 2 — Model Analytics
    # ════════════════════════════════════════════════════════════════════
    with tabs[1]:
        st.markdown('<div class="section-title" style="font-size:1.3rem;">📊 Model Performance Analytics</div>', unsafe_allow_html=True)

        # Metrics comparison table
        metrics_map = meta["metrics"]
        rows = []
        for model_name, m in metrics_map.items():
            rows.append({
                "Model": model_name,
                "Accuracy":  f"{m['accuracy']:.3f}",
                "Precision": f"{m['precision']:.3f}",
                "Recall":    f"{m['recall']:.3f}",
                "F1-Score":  f"{m['f1_score']:.3f}",
                "ROC-AUC":   f"{m['roc_auc']:.3f}",
            })
        st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)

        col1, col2 = st.columns(2)

        # ROC Curves
        with col1:
            roc_path = os.path.join(BASE, "roc_curves.png")
            if os.path.exists(roc_path):
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="section-title">📈 ROC Curves</div>', unsafe_allow_html=True)
                st.image(roc_path, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

        # Confusion Matrices
        with col2:
            cm_path = os.path.join(BASE, "confusion_matrices.png")
            if os.path.exists(cm_path):
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="section-title">🔢 Confusion Matrices</div>', unsafe_allow_html=True)
                st.image(cm_path, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

        # Metric comparison bar chart
        mc_path = os.path.join(BASE, "metrics_comparison.png")
        if os.path.exists(mc_path):
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">📊 Metric Comparison Chart</div>', unsafe_allow_html=True)
            st.image(mc_path, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Best model highlight
        best = max(metrics_map.items(), key=lambda x: x[1]["roc_auc"])
        st.markdown(f"""
        <div class="card card-blue" style="text-align:center;">
            <div style="font-size:1.1rem;font-weight:700;color:#1e3a5f;">🏆 Recommended Model: {best[0]}</div>
            <p style="color:#555;">Achieves the highest ROC-AUC of <strong>{best[1]['roc_auc']:.3f}</strong> —
            best discriminative ability between defaulters and non-defaulters, with the highest recall ({best[1]['recall']:.3f})
            for catching true credit risks. Fully interpretable via logistic coefficients, which is critical for
            regulated lending decisions.</p>
        </div>
        """, unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════
    #  TAB 3 — Feature Insights
    # ════════════════════════════════════════════════════════════════════
    with tabs[2]:
        st.markdown('<div class="section-title" style="font-size:1.3rem;">📈 Feature Engineering & Importance</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([1, 1])
        with col1:
            fi_path = os.path.join(BASE, "feature_importance.png")
            if os.path.exists(fi_path):
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="section-title">🌲 Random Forest — Top 15 Feature Importances</div>', unsafe_allow_html=True)
                st.image(fi_path, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="card card-teal">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">⚙️ Engineered Features</div>', unsafe_allow_html=True)
            features_info = [
                ("debt_to_income_ratio",          "Monthly debt ÷ monthly income — core affordability signal"),
                ("loan_to_income_ratio",           "Requested loan ÷ annual income — relative borrowing size"),
                ("savings_to_loan_ratio",          "Savings buffer relative to the loan amount"),
                ("total_available_funds",          "Savings + checking balance aggregate"),
                ("funds_to_loan_ratio",            "Total liquid assets vs. loan size"),
                ("credit_lines_per_year_history",  "Credit velocity: lines opened per year of history"),
                ("delinquency_score",              "Weighted: late payments + public records + inquiries"),
                ("income_per_credit_line",         "Income spread across all open credit lines"),
                ("is_high_utilization",            "Binary flag: utilization > 70%"),
                ("monthly_income",                 "Annual income ÷ 12 for monthly alignment"),
                ("loan_term_years",                "Loan term in years for time-scale alignment"),
            ]
            for feat, desc in features_info:
                st.markdown(f"""
                <div style="padding:6px 0;border-bottom:1px solid #e5e7eb;">
                    <span style="font-weight:700;color:#0f766e;">{feat}</span><br>
                    <span style="color:#555;font-size:.85rem;">{desc}</span>
                </div>
                """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Raw features list
        st.markdown('<div class="card card-blue">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📋 Raw Input Features</div>', unsafe_allow_html=True)
        raw_cols = st.columns(4)
        raw_features = [
            "age","annual_income","employment_length_years","credit_history_length_years",
            "existing_loans_count","num_credit_lines","loan_amount","loan_term_months",
            "savings_balance","checking_balance","monthly_debt_payments","loan_purpose",
            "housing_status","job_type","marital_status","education_level",
            "num_late_payments_2yrs","public_records_count","credit_inquiries_6m","credit_utilization_ratio"
        ]
        per_col = len(raw_features) // 4 + 1
        for i, col in enumerate(raw_cols):
            for feat in raw_features[i*per_col:(i+1)*per_col]:
                col.markdown(f'<span class="metric-pill">{feat}</span>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    models, meta = load_models()
    render_sidebar(models, meta)
    render_main(models, meta)

if __name__ == "__main__":
    main()
