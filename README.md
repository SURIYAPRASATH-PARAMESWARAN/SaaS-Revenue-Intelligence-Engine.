# SaaS Revenue Intelligence & Forecasting Engine

This project demonstrates how subscription analytics can be transformed into a **revenue intelligence system** combining:

- Cohort retention modeling  
- Monthly recurring revenue tracking  
- Time-series feature engineering  
- Baseline forecasting  
- Model benchmarking under holdout evaluation  

The objective is not just to visualize trends — but to build a reproducible pipeline that answers:

> Can we forecast SaaS MRR better than naive persistence models?

---

---

## 📌 Business Context

SaaS companies rely on **Monthly Recurring Revenue (MRR)** as their primary growth metric.

However:

- Raw subscription tables are not analytics-ready  
- Cohort retention is often misunderstood  
- Revenue expansion vs contraction is hidden without proper indexing  
- Forecasting is frequently done without benchmarking against baselines  

This project builds a structured system that:

1. Converts raw subscription data into a customer-month fact table  
2. Computes logo & revenue cohort matrices  
3. Tracks monthly MRR evolution  
4. Benchmarks forecasting strategies on a holdout period  
5. Compares naive vs lag-based regression models  

---

---

## 🧠 Solution Architecture

### 1️⃣ Customer-Month Fact Table

Granularity:

(account_id, month)


Features:
- `mrr_amount`
- `is_active`
- `cohort_month`
- `month_index` (months since signup)

This engineered dataset powers all downstream analytics.

---

### 2️⃣ Revenue Intelligence Metrics

Generated outputs:

#### Monthly Revenue Table
- Total MRR
- Active accounts
- Logo retention rate
- Revenue retention rate

Saved as:

outputs/tables/monthly_revenue.csv


---

#### Logo Cohort Matrix
Retention indexed by account activity.

Saved as:

outputs/tables/logo_cohort_matrix.csv


---

#### Revenue Cohort Matrix
Revenue retention indexed to cohort month 0 (shows expansion when > 1.0).

Saved as:

outputs/tables/revenue_cohort_matrix.csv


---

---

## 📈 Forecasting Framework

Target:

Total MRR


Evaluation strategy:
- Final 6 months held out as test set
- All models evaluated using:
  - MAE
  - RMSE
  - MAPE (%)

---

### 🔹 Baseline Models

- `naive_last` (persistence model)
- `moving_avg_3`
- `seasonal_naive_12`

---

### 🔹 Lag-Based Regression Model

A supervised regression model using:

- Lag 1
- Lag 2
- Lag 3

This converts time-series forecasting into tabular ML via feature engineering.

Model:

linear_lag_3


---

### 🏆 Model Comparison

Saved as:

outputs/tables/forecast_model_comparison.csv


Example ranking (sorted by RMSE):

| model             | MAE      | RMSE     | MAPE |
|------------------|----------|----------|------|
| linear_lag_3     | lowest   | lowest   | best |
| naive_last       | higher   | higher   | —    |
| moving_avg_3     | higher   | higher   | —    |
| seasonal_naive_12| worst    | worst    | —    |

The lag-based regression model outperforms naive baselines.

---

---

## 📊 Forecast Visualization

Saved figure:

outputs/figures/mrr_baseline_forecast.png


The visualization shows:
- Historical training period
- Test period
- Naive forecast overlay
- Train/test boundary

---

---

## 🛠 Technology Stack

- Python
- Pandas
- scikit-learn
- Matplotlib
- Structured modular pipeline (`src/` architecture)

---

---

## 📂 Project Structure

src/
transform/
build_customer_month.py
metrics/
cohorts.py
forecast/
baselines.py
viz/
plots.py

data/
raw/

outputs/
tables/
figures/

run_pipeline.py
README.md


---

---

## ▶️ How to Run

From project root:

```bash
python run_pipeline.py
