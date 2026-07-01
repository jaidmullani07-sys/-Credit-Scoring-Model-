# =============================================================================
#  save_model.py
#  Run this ONCE before launching app.py to train and save the ML models.
#  This script does NOT modify 02_pipeline.py or any existing ML logic.
#  It simply re-runs the same training and saves each model as a .pkl file.
# =============================================================================

import json
import numpy as np
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, roc_auc_score)

RANDOM_STATE = 42
BASE = os.path.dirname(os.path.abspath(__file__))

print("=" * 60)
print("  Credit Scoring Model — Save Models for Web App")
print("=" * 60)

# ── Load data (same as 02_pipeline.py) ────────────────────────────────────────
csv_path = os.path.join(BASE, "credit_data_raw.csv")
if not os.path.exists(csv_path):
    raise FileNotFoundError(
        "credit_data_raw.csv not found. "
        "Please run  python 01_generate_data.py  first."
    )

df = pd.read_csv(csv_path)
print(f"\n✔ Loaded dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")

# ── Feature engineering (identical to 02_pipeline.py — NOT modified) ──────────
df["monthly_income"]               = df["annual_income"] / 12
df["debt_to_income_ratio"]         = (df["monthly_debt_payments"] / df["monthly_income"]).replace([np.inf, -np.inf], np.nan)
df["loan_to_income_ratio"]         = (df["loan_amount"] / df["annual_income"]).replace([np.inf, -np.inf], np.nan)
df["savings_to_loan_ratio"]        = df["savings_balance"] / (df["loan_amount"] + 1)
df["total_available_funds"]        = df["savings_balance"].fillna(0) + df["checking_balance"].fillna(0)
df["funds_to_loan_ratio"]          = df["total_available_funds"] / (df["loan_amount"] + 1)
df["credit_lines_per_year_history"]= df["num_credit_lines"] / (df["credit_history_length_years"] + 1)
df["delinquency_score"]            = (df["num_late_payments_2yrs"] * 1.0 +
                                      df["public_records_count"]   * 2.0 +
                                      df["credit_inquiries_6m"]    * 0.5)
df["income_per_credit_line"]       = df["annual_income"] / (df["num_credit_lines"] + 1)
df["is_high_utilization"]          = (df["credit_utilization_ratio"] > 0.7).astype(int)
df["loan_term_years"]              = df["loan_term_months"] / 12

target = "default"
y = df[target]
X = df.drop(columns=[target])

numeric_features     = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

# ── Train / test split (identical to 02_pipeline.py) ──────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
)

# ── Preprocessing (identical to 02_pipeline.py) ────────────────────────────────
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot",  OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer,     numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

# ── Models (identical to 02_pipeline.py) ──────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000, random_state=RANDOM_STATE, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=6, min_samples_leaf=30, random_state=RANDOM_STATE, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=400, max_depth=10, min_samples_leaf=10,
        random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1),
}

# ── Train, evaluate, and save ─────────────────────────────────────────────────
metrics = {}
print()
for name, clf in models.items():
    print(f"Training {name}…", end=" ", flush=True)

    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    metrics[name] = {
        "accuracy":  round(accuracy_score (y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall":    round(recall_score   (y_test, y_pred), 4),
        "f1_score":  round(f1_score       (y_test, y_pred), 4),
        "roc_auc":   round(roc_auc_score  (y_test, y_prob), 4),
    }

    fname = f"model_{name.lower().replace(' ', '_')}.pkl"
    joblib.dump(pipe, os.path.join(BASE, fname))
    print(f"saved → {fname}  |  AUC={metrics[name]['roc_auc']}")

# ── Save metadata (feature lists + metrics) ────────────────────────────────────
meta = {
    "numeric_features":     numeric_features,
    "categorical_features": categorical_features,
    "metrics":              metrics,
}
joblib.dump(meta, os.path.join(BASE, "model_meta.pkl"))

print("\n✔ model_meta.pkl saved")
print("\n" + "=" * 60)
print("  All models saved successfully!")
print("  You can now launch the web app with:")
print()
print("      streamlit run app.py")
print("=" * 60 + "\n")
