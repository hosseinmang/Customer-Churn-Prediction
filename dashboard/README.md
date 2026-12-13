# Telco Churn & Actuarial Persistency Dashboard

Interactive Streamlit application visualizing portfolio churn risk, Kaplan–Meier persistency curves, calibrated prediction diagnostics, and Verbraken et al. (2013) Expected Maximum Profit (EMP) retention economics.

## Run Locally

From the repository root:

```bash
pip install -r requirements.txt
streamlit run dashboard/streamlit_app.py
```

The application loads `data/Telco_customer_churn.xlsx`, the fitted scikit-learn pipeline (`models/churn_pipeline.joblib`), and verified evaluation metrics (`models/model_metadata.json`).
