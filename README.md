# Credit-Risk-Modelling
# Credit-Risk-Modelling
As part of Academic capstone project , I buld credit reik modelling project
Downloaded the csv file from kaggle , containing 300000+ rows and 150+columns.
Tools and Libraries I used: python, numpy, pandas, matplotlib, logistic regression, scikit learn, 
What dta tell about?  Data shows the details of customers of a financial company who are applying for a loan like annual income, emplyoment length, FICO score etc loan_status as target variable.
--Cleaned the data using pandas, replaced categorical nan values with mode, and numerical nan values with median. Removed columns which got added after approving the loan and has >30% missing data.
-- removed the outlier i.e annual income>10000000  and kept the loan amount  data records between 1000 and 40000.
--calculated default rate by loan amount,income level,employment length,loan pupose and loan grade, visualized the dataas bar chart and line chart using matplotlib.
            
-- Created binary variable for the target variable.
--performed hypothesis testing on ( income and default rate),(employment type and default),(loan term and default).
---performed feature engineering, added columns - df['credit_utilization_rate']=(df['revol_bal']/df['total_rev_hi_lim'])*100 , age of credit history-df['credit_history_age']=current_year - df['earliest_credit_year'],  Income per Installment Ratio
df['income_per_installment']=df['annual_inc']/(12*df['installment']) , Loan to Income ratio
df['loan_to_income'] = df['loan_amnt']/df['annual_inc'],
High Risk Purpose
df['high_risk_purpose'] = df['purpose'].apply(lambda x:1 if x in ['small_business','other'] else 0)
 FICO Category
bins=[0,600,670,740,800,850]
labels = ['poor','fair','good','very good','excellent']
df['fico_category'] = pd.cut(df['fico_range_low'],bins=bins, labels=labels)

made correlation matrix , prpared dummies for categorical columns
build a logistic regression model with 76% accuracy , visulaized the ROC Curve, divided customers into segments: high risk, low risk, medim risk and calculated default rate per segment.
