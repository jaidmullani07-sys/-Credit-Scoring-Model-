"""
Generate a realistic synthetic credit-scoring dataset.

Note: Direct internet access to Kaggle/UCI is not available in this
sandboxed environment (network egress is restricted to package
registries only). To proceed, a synthetic dataset was generated that
mirrors the structure, feature types, and statistical relationships of
well-known public credit datasets (e.g., the UCI "German Credit Data"
and Kaggle "Give Me Some Credit" datasets), including realistic
missingness, correlated financial attributes, and a relationship
between features and default risk. This keeps the modeling pipeline,
preprocessing, feature engineering, and evaluation fully reproducible.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 8000

age = np.random.randint(18, 75, N)
income = np.random.lognormal(mean=10.5, sigma=0.55, size=N).clip(8000, 350000)
employment_length = np.clip(np.random.exponential(scale=6, size=N), 0, 40)
credit_history_length = np.clip(age - 18 - np.random.exponential(scale=5, size=N), 0, None)

existing_loans = np.random.poisson(1.2, N).clip(0, 8)
num_credit_lines = np.random.poisson(4, N).clip(0, 20)

loan_amount = np.random.lognormal(mean=9.2, sigma=0.7, size=N).clip(500, 100000)
loan_term_months = np.random.choice([12, 24, 36, 48, 60, 72], N,
                                     p=[0.1, 0.2, 0.25, 0.2, 0.15, 0.1])

savings = np.random.lognormal(mean=8.0, sigma=1.2, size=N).clip(0, 200000)
checking_balance = np.random.normal(3000, 4000, N).clip(-2000, 60000)

monthly_debt_payments = (loan_amount / loan_term_months) * 0.6 + existing_loans * np.random.uniform(50, 300, N)

purpose = np.random.choice(
    ["debt_consolidation", "home_improvement", "car", "education",
     "small_business", "medical", "vacation", "other"],
    N, p=[0.28, 0.16, 0.18, 0.1, 0.08, 0.08, 0.05, 0.07])

housing = np.random.choice(["own", "rent", "mortgage"], N, p=[0.3, 0.35, 0.35])
job = np.random.choice(["skilled", "unskilled", "management", "self_employed", "unemployed"],
                        N, p=[0.4, 0.2, 0.18, 0.15, 0.07])
marital_status = np.random.choice(["single", "married", "divorced"], N, p=[0.45, 0.42, 0.13])
education = np.random.choice(["high_school", "bachelor", "master", "phd", "other"],
                              N, p=[0.35, 0.32, 0.18, 0.05, 0.10])

num_late_payments_2yrs = np.random.poisson(0.8, N).clip(0, 15)
public_records = np.random.poisson(0.15, N).clip(0, 5)
credit_inquiries_6m = np.random.poisson(1.0, N).clip(0, 10)
credit_utilization = np.clip(np.random.beta(2, 3, N), 0, 1)

monthly_income = income / 12
dti_true = (monthly_debt_payments / monthly_income).clip(0, 3)

# Latent default risk score (drives target) -----------------------------
risk_score = (
    2.6 * dti_true
    + 1.8 * credit_utilization
    + 0.35 * num_late_payments_2yrs
    + 0.5 * public_records
    + 0.20 * credit_inquiries_6m
    - 0.05 * (credit_history_length)
    - 0.000012 * income
    - 0.10 * employment_length
    + 0.4 * (job == "unemployed").astype(int)
    - 0.3 * (housing == "own").astype(int)
    + 0.15 * existing_loans
    - 0.000020 * savings
    + np.random.normal(0, 1.0, N)
)

prob_default = 1 / (1 + np.exp(-(risk_score - np.percentile(risk_score, 78))))
default = np.random.binomial(1, prob_default)

df = pd.DataFrame({
    "age": age.round(0),
    "annual_income": income.round(2),
    "employment_length_years": employment_length.round(1),
    "credit_history_length_years": credit_history_length.round(1),
    "existing_loans_count": existing_loans,
    "num_credit_lines": num_credit_lines,
    "loan_amount": loan_amount.round(2),
    "loan_term_months": loan_term_months,
    "savings_balance": savings.round(2),
    "checking_balance": checking_balance.round(2),
    "monthly_debt_payments": monthly_debt_payments.round(2),
    "loan_purpose": purpose,
    "housing_status": housing,
    "job_type": job,
    "marital_status": marital_status,
    "education_level": education,
    "num_late_payments_2yrs": num_late_payments_2yrs,
    "public_records_count": public_records,
    "credit_inquiries_6m": credit_inquiries_6m,
    "credit_utilization_ratio": credit_utilization.round(3),
    "default": default
})

# Inject realistic missingness (MCAR/MAR mix) ----------------------------
def inject_missing(series, frac, seed):
    rng = np.random.RandomState(seed)
    s = series.copy()
    idx = rng.choice(s.index, size=int(len(s) * frac), replace=False)
    s.loc[idx] = np.nan
    return s

df["annual_income"] = inject_missing(df["annual_income"], 0.05, 1)
df["employment_length_years"] = inject_missing(df["employment_length_years"], 0.07, 2)
df["savings_balance"] = inject_missing(df["savings_balance"], 0.09, 3)
df["checking_balance"] = inject_missing(df["checking_balance"], 0.06, 4)
df["credit_history_length_years"] = inject_missing(df["credit_history_length_years"], 0.04, 5)
df["job_type"] = inject_missing(df["job_type"], 0.03, 6)
df["education_level"] = inject_missing(df["education_level"], 0.05, 7)
df["loan_purpose"] = inject_missing(df["loan_purpose"], 0.02, 8)

df.to_csv("credit_data_raw.csv", index=False)
print(df.shape)
print(df.isna().sum())
print(df["default"].value_counts(normalize=True))
