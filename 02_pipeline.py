import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, roc_curve,
                              confusion_matrix, classification_report)

RANDOM_STATE = 42
OUT = "."

# ---------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------
df = pd.read_csv(f"{OUT}/credit_data_raw.csv")

# ---------------------------------------------------------------------
# 2. Feature engineering (done before split since these are deterministic
#    row-wise transforms that don't leak target information)
# ---------------------------------------------------------------------
df["monthly_income"] = df["annual_income"] / 12
df["debt_to_income_ratio"] = (df["monthly_debt_payments"] / df["monthly_income"]).replace(
    [np.inf, -np.inf], np.nan)
df["loan_to_income_ratio"] = (df["loan_amount"] / df["annual_income"]).replace(
    [np.inf, -np.inf], np.nan)
df["savings_to_loan_ratio"] = (df["savings_balance"] / (df["loan_amount"] + 1))
df["total_available_funds"] = df["savings_balance"].fillna(0) + df["checking_balance"].fillna(0)
df["funds_to_loan_ratio"] = df["total_available_funds"] / (df["loan_amount"] + 1)
df["credit_lines_per_year_history"] = df["num_credit_lines"] / (df["credit_history_length_years"] + 1)
df["delinquency_score"] = (df["num_late_payments_2yrs"] * 1.0 +
                            df["public_records_count"] * 2.0 +
                            df["credit_inquiries_6m"] * 0.5)
df["income_per_credit_line"] = df["annual_income"] / (df["num_credit_lines"] + 1)
df["is_high_utilization"] = (df["credit_utilization_ratio"] > 0.7).astype(int)
df["loan_term_years"] = df["loan_term_months"] / 12

target = "default"
y = df[target]
X = df.drop(columns=[target])

numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)

# ---------------------------------------------------------------------
# 3. Train/test split (70/30, stratified)
# ---------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y)

print("Train shape:", X_train.shape, "Test shape:", X_test.shape)
print("Train default rate:", y_train.mean(), "Test default rate:", y_test.mean())

# ---------------------------------------------------------------------
# 4. Preprocessing pipeline
#    - numeric: median imputation + standardization
#    - categorical: most-frequent imputation + one-hot encoding
# ---------------------------------------------------------------------
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# ---------------------------------------------------------------------
# 5. Models
# ---------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=30, random_state=RANDOM_STATE, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=10,
                                             random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1)
}

results = {}
roc_data = {}
fitted_pipelines = {}

for name, clf in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
    pipe.fit(X_train, y_train)
    fitted_pipelines[name] = pipe

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    results[name] = {
        "accuracy": acc, "precision": prec, "recall": rec,
        "f1_score": f1, "roc_auc": auc,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True)
    }
    roc_data[name] = (fpr.tolist(), tpr.tolist(), auc)

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f}  Precision: {prec:.4f}  Recall: {rec:.4f}  F1: {f1:.4f}  ROC-AUC: {auc:.4f}")
    print("Confusion matrix:\n", cm)

with open(f"{OUT}/results.json", "w") as f:
    json.dump(results, f, indent=2)

with open(f"{OUT}/roc_data.json", "w") as f:
    json.dump(roc_data, f, indent=2)

# ---------------------------------------------------------------------
# 6. Visuals: ROC curves (combined) + confusion matrices (per model)
# ---------------------------------------------------------------------
plt.figure(figsize=(7, 6))
colors = {"Logistic Regression": "#2563eb", "Decision Tree": "#16a34a", "Random Forest": "#dc2626"}
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=colors[name], linewidth=2)
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Random classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Credit Default Models")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{OUT}/roc_curves.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, res) in zip(axes, results.items()):
    cm = np.array(res["confusion_matrix"])
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(name, fontsize=11)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No Default", "Default"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No Default", "Default"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/confusion_matrices.png", dpi=150)
plt.close()

# Metric comparison bar chart
metrics_df = pd.DataFrame({name: {k: v for k, v in res.items() if k in
                                   ["accuracy", "precision", "recall", "f1_score", "roc_auc"]}
                            for name, res in results.items()}).T
metrics_df.to_csv(f"{OUT}/metrics_summary.csv")
print("\nMetrics summary:\n", metrics_df)

ax = metrics_df.plot(kind="bar", figsize=(9, 5.5), colormap="viridis", rot=0)
ax.set_title("Model Performance Comparison")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.0)
ax.legend(loc="lower right", ncol=2)
plt.tight_layout()
plt.savefig(f"{OUT}/metrics_comparison.png", dpi=150)
plt.close()

# Feature importance for Random Forest
rf_pipe = fitted_pipelines["Random Forest"]
ohe = rf_pipe.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
cat_names = list(ohe.get_feature_names_out(categorical_features))
all_feature_names = numeric_features + cat_names
importances = rf_pipe.named_steps["classifier"].feature_importances_
fi = pd.Series(importances, index=all_feature_names).sort_values(ascending=False).head(15)
fi.to_csv(f"{OUT}/rf_feature_importance.csv")

plt.figure(figsize=(8, 6))
fi.sort_values().plot(kind="barh", color="#0f766e")
plt.title("Top 15 Feature Importances — Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{OUT}/feature_importance.png", dpi=150)
plt.close()

print("\nDone. Artifacts saved to", OUT)
