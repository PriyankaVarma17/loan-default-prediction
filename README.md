# Loan Default Prediction System

A machine learning classification model that predicts which loan applicants are likely to default, with the decision threshold tuned to minimise **business cost** rather than just maximise accuracy.

![Default rate by checking status, credit history and savings](images/default_rate.png)

## Business question
Which loan applicants are likely to default, and how should a lender set its approval cut-off when approving a defaulter costs **5×** more than rejecting a good customer?

## Data
- **Statlog (German Credit Data)** from the UCI Machine Learning Repository: 1,000 loan applicants, 20 attributes, good or bad credit risk label
- Attributes include checking account status, loan duration and amount, credit history, purpose, savings, employment, age and housing
- File: `data/german.data` (decoded into readable labels in the notebook)

## Approach
1. **Data decoding and checks:** mapped coded values (e.g. `A11`) to readable categories; no missing values
2. **EDA:** default rates by checking status, credit history, savings and loan purpose; distributions of duration, amount and age
3. **Feature engineering:** monthly repayment burden, long-loan flag, young-applicant flag, savings flag; excluded the sex/marital-status attribute for fairness
4. **Modelling:** scikit-learn pipelines (scaling and one-hot encoding) with Logistic Regression, Random Forest and Gradient Boosting, using stratified 5-fold cross-validation
5. **Cost-based threshold tuning:** chose the cut-off that minimises 5 × (missed defaults) + 1 × (wrongly rejected good applicants)
6. **Interpretation:** logistic regression coefficients to show what raises or lowers risk

## Results

| Model | CV AUC | Test AUC |
|---|---|---|
| Logistic Regression | 0.761 | 0.805 |
| **Random Forest** | **0.791** | **0.814** |
| Gradient Boosting | 0.762 | 0.809 |

With a cost-optimised threshold of 0.35, the Random Forest **catches 87% of defaulters** and reduces expected cost on the test set **from 375 (approve everyone) to 131, about 65% lower**.

## Key insights
- **Checking account status is the strongest signal:** a negative balance means a 49% default rate, compared with 12% for applicants with no checking account at this bank.
- **Longer and larger loans are riskier.** Education and new-car loans default most often.
- **Savings and a clean credit history reduce risk.**
- **Choosing the threshold by cost matters:** the default 0.5 cut-off leaves money on the table when the two kinds of error have different costs.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook loan_default_prediction.ipynb
```

## Tools
Python · pandas · NumPy · scikit-learn (Pipelines, ColumnTransformer) · matplotlib · seaborn · Jupyter

## Author

**Priyanka Varma**, Data Scientist based in Sydney, Australia · [GitHub](https://github.com/PriyankaVarma17) · [LinkedIn](https://www.linkedin.com/in/priyanka-varma-177865290)
