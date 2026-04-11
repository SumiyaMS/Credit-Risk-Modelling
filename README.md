# Credit-Risk-Modelling
# Credit-Risk-Modelling
Problem Statement
Financial institutions face significant losses from loan defaults. Traditional credit assessment methods often fail to capture the full risk profile of borrowers, leading to poor lending decisions.
This project builds a data-driven credit risk model that:

Predicts the probability of loan default for each borrower
Segments borrowers into Low / Medium / High risk tiers
Applies risk-based pricing logic using Loss Given Default (LGD) and risk premiums
Quantifies the potential business impact of deploying the model at scale.

Dataset

Source: Lending Club Loan Dataset — Kaggle
Size: 2,260,000+ rows × 150+ columns
Target variable: loan_status (Default / Non-Default)
Key features: Annual income, FICO score, employment length, loan grade, loan purpose, revolving balance, and more

Credit-Risk-Modelling/
│
├── 01_EDA_and_Data_Cleaning.ipynb        # Exploratory data analysis & preprocessing
├── 02_Statistical_Analysis.ipynb         # Hypothesis testing & statistical validation
├── 03_Model_Building.ipynb               # Feature engineering, model training & evaluation
└── README.md

NotebookWhat it covers01_EDA_and_Data_Cleaning.ipynbMissing value treatment, outlier removal, default rate analysis by loan grade / income level / purpose, distribution plots02_Statistical_Analysis.ipynbChi-square tests, t-tests on income vs default, employment type vs default, loan term vs default03_Model_Building.ipynbFeature engineering, SMOTE for class imbalance, logistic regression, ROC-AUC, credit scoring (300–900 scale), risk tier segmentation.

Key Results
MetricValueModel accuracy76.1%AUC-ROC score0.713Portfolio default rate (before)18%Portfolio default rate (after optimization)13%Projected annual loss savings$3.5M.

Methodology
1. Data Cleaning

Replaced categorical NaN values with mode; numerical NaN with median
Removed post-approval leakage columns (data added after loan approval)
Dropped columns with >30% missing values
Removed outliers: annual income > $10M; kept loan amounts between $1,000–$40,000

2. Exploratory Data Analysis

Calculated default rates segmented by: loan amount, income level, employment length, loan purpose, loan grade
Visualized distributions and trends using Matplotlib bar charts and line plots

3. Statistical Testing (Hypothesis Tests)

Income level vs default rate (t-test)
Employment type vs default (chi-square)
Loan term vs default (chi-square).
FEATURE ENGINEERING:New features created to capture credit behaviour.

df['credit_utilization_rate']   = (df['revol_bal'] / df['total_rev_hi_lim']) * 100
df['credit_history_age']        = current_year - df['earliest_credit_year']
df['income_per_installment']    = df['annual_inc'] / (12 * df['installment'])
df['loan_to_income']            = df['loan_amnt'] / df['annual_inc']
df['high_risk_purpose']         = df['purpose'].apply(lambda x: 1 if x in ['small_business', 'other'] else 0)

# FICO category binning
bins   = [0, 600, 670, 740, 800, 850]
labels = ['Poor', 'Fair', 'Good', 'Very Good', 'Excellent']
df['fico_category'] = pd.cut(df['fico_range_low'], bins=bins, labels=labels).

5. Modelling

Handled class imbalance using SMOTE (Synthetic Minority Oversampling)
Trained Logistic Regression classifier (scikit-learn)
Evaluated using accuracy, AUC-ROC, precision, recall, and F1-score
Tuned classification threshold to optimise for business impact (reducing false negatives)

6. Credit Scoring & Risk Segmentation
Borrowers are scored on a 300–900 scale (mirroring real-world FICO logic) and segmented into three tiers:
Risk TierScore RangeActionLow Risk750–900Standard rateMedium Risk600–749Risk premium appliedHigh Risk300–599Decline or high premium

Risk-based pricing uses Loss Given Default (LGD) estimates to assign appropriate interest rate premiums per segment.

Tech Stack:
ToolPurposePython 3.10Core languagePandas, NumPyData manipulationMatplotlibVisualisationScikit-LearnML modelling (Logistic Regression, SMOTE)TableauInteractive dashboard (risk tier breakdown).

Business Impact
By deploying this model to screen loan applications:

Portfolio default rate drops from 18% → 13% through optimised threshold tuning and risk segmentation
Projected $3.5M in annual loss savings on a mid-size loan portfolio
Enables automated, consistent credit decisions — reducing reliance on manual review.







































