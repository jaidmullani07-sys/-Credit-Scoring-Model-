# 🏦 Credit Scoring Model — Web Application

A professional, banking-style credit risk assessment dashboard built with **Streamlit**.

---

## ▶️ How to Run (Step-by-Step)

### Step 1 — Install dependencies
Open a terminal / Command Prompt inside the project folder, then run:
```
pip install -r requirements.txt
```

### Step 2 — Generate the dataset (first time only)
```
python 01_generate_data.py
```
Creates `credit_data_raw.csv` in the project folder.

### Step 3 — Save trained models (first time only)
```
python save_model.py
```
Trains all three models and saves them as `.pkl` files. Takes ~30 seconds.

### Step 4 — Launch the web app
```
streamlit run app.py
```
Your browser opens automatically at **http://localhost:8501**

---

## 📁 File Overview

| File | Purpose |
|---|---|
| `01_generate_data.py` | Creates the synthetic credit dataset |
| `02_pipeline.py` | Full ML pipeline (training, evaluation, charts) |
| `save_model.py` | Trains models and saves them for the web app |
| `app.py` | **Streamlit web application (UI only)** |
| `requirements.txt` | Python dependencies |
| `model_*.pkl` | Saved trained model pipelines |
| `model_meta.pkl` | Feature lists and performance metrics |
| `*.png` | Evaluation charts (ROC, confusion matrix, etc.) |

---

## 🌐 App Features

- **Credit Assessment tab** — fill in applicant details and get an instant prediction
- **Model Analytics tab** — ROC curves, confusion matrices, performance table
- **Feature Insights tab** — feature importances and engineering details
- **Sidebar** — project overview, dataset info, and live model metrics

---

## ⚠️ Notes

- Run `python save_model.py` **before** `streamlit run app.py`
- The ML logic in `02_pipeline.py` is **not modified** — `app.py` is frontend only
- Models are cached in memory after the first load (fast predictions)
