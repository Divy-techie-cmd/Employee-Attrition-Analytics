# 👥 Employee Attrition Analytics

HR analytics project that explains **why employees leave** and predicts **who is likely to leave next**,
so HR can intervene early. Combines exploratory analysis, predictive modelling and an interactive dashboard.

## What it does
- **Attrition KPIs:** headcount, leavers, attrition rate, estimated replacement cost
- **Driver analysis:** attrition by department, overtime, travel, marital status, satisfaction, tenure, age, income band, job level
- **Predictive models:** Logistic Regression and Random Forest (class-balanced), compared on ROC-AUC, precision, recall, F1
- **Explainability:** signed logistic-regression effects + random-forest feature importance
- **Risk scoring:** ranks current employees into High / Medium / Low flight risk
- **What-if tool:** change a profile (overtime, satisfaction, income...) and see the risk move
- **Streamlit dashboard** with CSV upload and downloadable at-risk list

## Project Structure
```
employee-attrition-analytics/
├── main.py                 # full pipeline -> outputs/ and models/
├── app.py                  # Streamlit dashboard
├── requirements.txt
├── data/hr_data.csv        # generated sample data
├── outputs/                # charts and result tables
├── models/                 # saved model (joblib)
└── src/
    ├── generate_data.py
    ├── preprocess.py
    ├── eda.py
    └── model.py
```

## Run Locally
```bash
git clone https://github.com/Divya-techie-cmd/employee-attrition-analytics.git
cd employee-attrition-analytics
python -m venv .venv
.venv\Scripts\activate           # Windows
pip install -r requirements.txt
python src/generate_data.py
python main.py
streamlit run app.py
```

## Using Your Own Data
CSV needs an `attrition` column (Yes/No) plus any employee attributes. Numeric and categorical
columns are detected automatically. The IBM HR Analytics dataset works after lower-casing column names.

## Method
1. Clean data and normalise the target
2. Rate-based EDA across HR dimensions
3. Stratified 75/25 split; scaling + one-hot encoding in a single sklearn `Pipeline`
4. Class-weighted models to handle the imbalanced target
5. Final model refit on all data to score current employees (top 10% = High risk, next 20% = Medium)

## Responsible use
Predictions support retention conversations; they should not be used alone for any employment decision.
Review features such as age, gender and marital status for fairness before acting on the model.

## Tech Stack
Python - Pandas - NumPy - scikit-learn - Matplotlib - Plotly - Streamlit

## Author
**Divytosh Upadhyay** - [GitHub](https://github.com/Divya-techie-cmd)
