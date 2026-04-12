# Credit Risk Prediction & Loan Default Analysis

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3-orange?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0-150458?logo=pandas&logoColor=white)
![Tableau](https://img.shields.io/badge/Tableau-Dashboard-E97627?logo=tableau&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

> End-to-end credit risk prediction on 2.26M+ loan records using logistic regression, SMOTE, and risk-tier segmentation — projecting **$3.5M in annual loss savings**.

---

## Problem Statement

Financial institutions face significant losses from loan defaults. Traditional credit assessment methods often fail to capture the full risk profile of borrowers, leading to poor lending decisions.

This project builds a **data-driven credit risk model** that:
- Predicts the probability of loan default for each borrower
- Segments borrowers into Low / Medium / High risk tiers
- Applies risk-based pricing logic using Loss Given Default (LGD) and risk premiums
- Quantifies the potential business impact of deploying the model at scale

---

## Dataset

- **Source:** [Lending Club Loan Dataset — Kaggle](https://www.kaggle.com/)
- **Size:** 2,260,000+ rows × 150+ columns
- **Target variable:** `loan_status` (Default / Non-Default)
- **Key features:** Annual income, FICO score, employment length, loan grade, loan purpose, revolving balance, and more

---

## Project Structure

```
Credit-Risk-Modelling/
│
├── 01_EDA_and_Data_Cleaning.ipynb        # Exploratory data analysis & preprocessing
├── 02_Statistical_Analysis.ipynb         # Hypothesis testing & statistical validation
├── 03_Model_Building.ipynb               # Feature engineering, model training & evaluation
└── README.md
```

### Notebook Guide

| Notebook | What it covers |
|---|---|
| `01_EDA_and_Data_Cleaning.ipynb` | Missing value treatment, outlier removal, default rate analysis by loan grade / income level / purpose, distribution plots |
| `02_Statistical_Analysis.ipynb` | Chi-square tests, t-tests on income vs default, employment type vs default, loan term vs default |
| `03_Model_Building.ipynb` | Feature engineering, SMOTE for class imbalance, logistic regression, ROC-AUC, credit scoring (300–900 scale), risk tier segmentation |

---

## Key Results

| Metric | Value |
|---|---|
| Model accuracy | **76.1%** |
| AUC-ROC score | **0.713** |
| Portfolio default rate (before) | 18% |
| Portfolio default rate (after optimization) | 13% |
| **Projected annual loss savings** | **$3.5M** |

---

## Methodology

### 1. Data Cleaning
- Replaced categorical NaN values with mode; numerical NaN with median
- Removed post-approval leakage columns (data added after loan approval)
- Dropped columns with >30% missing values
- Removed outliers: annual income > $10M; kept loan amounts between $1,000–$40,000

### 2. Exploratory Data Analysis
- Calculated default rates segmented by: loan amount, income level, employment length, loan purpose, loan grade
- Visualized distributions and trends using Matplotlib bar charts and line plots

### 3. Statistical Testing (Hypothesis Tests)
- Income level vs default rate (t-test)
- Employment type vs default (chi-square)
- Loan term vs default (chi-square)

### 4. Feature Engineering
New features created to capture credit behaviour:

```python
df['credit_utilization_rate']   = (df['revol_bal'] / df['total_rev_hi_lim']) * 100
df['credit_history_age']        = current_year - df['earliest_credit_year']
df['income_per_installment']    = df['annual_inc'] / (12 * df['installment'])
df['loan_to_income']            = df['loan_amnt'] / df['annual_inc']
df['high_risk_purpose']         = df['purpose'].apply(lambda x: 1 if x in ['small_business', 'other'] else 0)

# FICO category binning
bins   = [0, 600, 670, 740, 800, 850]
labels = ['Poor', 'Fair', 'Good', 'Very Good', 'Excellent']
df['fico_category'] = pd.cut(df['fico_range_low'], bins=bins, labels=labels)
```

### 5. Modelling
- Handled class imbalance using **SMOTE** (Synthetic Minority Oversampling)
- Trained **Logistic Regression** classifier (scikit-learn)
- Evaluated using accuracy, AUC-ROC, precision, recall, and F1-score
- Tuned classification threshold to optimise for business impact (reducing false negatives)

### 6. Credit Scoring & Risk Segmentation

Borrowers are scored on a **300–900 scale** (mirroring real-world FICO logic) and segmented into three tiers:

| Risk Tier | Score Range | Action |
|---|---|---|
| Low Risk | 750–900 | Standard rate |
| Medium Risk | 600–749 | Risk premium applied |
| High Risk | 300–599 | Decline or high premium |

Risk-based pricing uses **Loss Given Default (LGD)** estimates to assign appropriate interest rate premiums per segment.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.10 | Core language |
| Pandas, NumPy | Data manipulation |
| Matplotlib | Visualisation |
| Scikit-Learn | ML modelling (Logistic Regression, SMOTE) |
| Tableau | Interactive dashboard (risk tier breakdown) |

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/SumiyaMS/Credit-Risk-Modelling.git
cd Credit-Risk-Modelling

# 2. Install dependencies
pip install pandas numpy matplotlib scikit-learn imbalanced-learn jupyter

# 3. Launch Jupyter
jupyter notebook

# 4. Run notebooks in order:
#    01 → 02 → 03
```

> **Note:** Download the Lending Club dataset from Kaggle and place the CSV in the project root before running the notebooks.

---

## Business Impact

By deploying this model to screen loan applications:

- Portfolio default rate drops from **18% → 13%** through optimised threshold tuning and risk segmentation
- Projected **$3.5M in annual loss savings** on a mid-size loan portfolio
- Enables automated, consistent credit decisions — reducing reliance on manual review

---

## Author

**Sumiya M S**
Minor in Business Analytics — IIT Mandi
[LinkedIn](https://linkedin.com/in/sumiya-ms) | [Email](mailto:mssumiya714@gmail.com)











































