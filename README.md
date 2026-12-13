# Customer Churn Prediction, Actuarial Survival & Profit-Driven Retention (EMPC)

An actuarial persistency, survival modelling, and profit-driven retention analytics project on the **IBM California Telecommunications Customer Churn** dataset ($N = 7{,}043$ subscribers; $1{,}869$ churned $= 26.54\\%$), upgraded for actuarial, quantitative-risk, recruiter, and academic review.

---

## Methodological & Engineering Upgrades

1. **Domain Integrity & Leakage Elimination:**
   - Restores honest IBM Telco feature names (`Contract`, `Internet Service`, `Monthly Charges`, `Total Charges`, `Tenure Months`, etc.), removing earlier unrealistic Telco-to-banking column re-labelling.
   - Audits and excludes post-hoc target proxies (`Churn Score`, `Churn Reason`, `Churn Label`) and the undocumented `CLTV` field from all predictive inputs.
   - Fixes whitespace `Total Charges` parsing ($11$ blank strings at `Tenure Months = 0` imputed to `0.0`), resolves `Tenure` × `Monthly Charges` multicollinearity (raw `Total Charges` VIF $= 10.17 \to$ `Avg_Monthly_Charge_Drift` VIF $= 1.00$), and collapses 7 exact-collinear `"No internet service"` / `"No phone service"` sub-dummies inside `scripts/preprocessing.py`.
2. **Dual Predictive Regimes (Leakage-Free Pipelines):**
   - **Active-Portfolio Monitoring Model** (`21` engineered/cleaned features including `Tenure Months`) for in-force retention targeting.
   - **Cohort Acquisition-Time Model** (time-zero covariates only, excluding attained tenure) to quantify survivorship endogeneity cleanly.
   - Evaluates 5-fold Stratified CV ($n_{\text{train}} = 5{,}634$) and stratified held-out test performance ($n_{\text{test}} = 1{,}409$) with **DeLong (1988)** paired ROC-AUC tests, stratified bootstrap 95% CIs, **Spiegelhalter (1986)** calibration Z-tests, Cox (1958) calibration slopes, and Top-Decile Lift.
3. **Actuarial Survival & Discounted CLV (`scripts/survival.py`):**
   - Computes **Kaplan–Meier** persistency curves with Greenwood log-log 95% CIs, monthly discrete lapse hazards $\hat{q}_t$, and **Mantel–Haenszel Log-Rank** tests across contract, payment, and service cohorts.
   - Fits a penalised **Cox Proportional Hazards** model on cohort covariates with held-out **Harrell's C-index**, Schoenfeld PH diagnostics, and discounted 24-month expected gross-margin remaining CLV ($m = 65\\%$, $r_{\text{annual}} = 10\\%$).
4. **Expected Maximum Profit (EMPC) & Individualised Targeting (`scripts/metrics.py`):**
   - Implements **Verbeke et al. (2012)** and **Verbraken, Verbeke & Baesens (2013)** Beta-integrated EMPC over uncertain retention save rates $\gamma \sim \text{Beta}(6, 14)$ ($\mathbb{E}[\gamma] = 0.30$), anchored to our empirically estimated actuarial CLV ($\$740$), alongside individualised positive-EV targeting (**Lemmens & Gupta, 2020**).

---

## Verified Results Summary

### Exploratory & Actuarial Survival Findings ($N = 7{,}043$)
- **Overall Churn Rate:** **26.54%** ($1{,}869 / 7{,}043$, 95% Wilson CI $[25.52\\%, 27.58\\%]$); realized churned monthly recurring revenue $= \$139{,}130.85$ ($30.5\\%$ of total $\$456{,}116.60$ MRR).
- **Verified Numerical Correlations:** `Tenure Months`–`Total Charges` $= 0.8262$; `Monthly Charges`–`Total Charges` $= 0.6512$; `Tenure Months`–`Churn Value` $= -0.3522$.
- **Key Risk Drivers:**
  - `Contract`: `Month-to-month` churns at **42.71%** vs. `One year` (**11.27%**) and `Two year` (**2.83%**); Log-Rank $\chi^2 = 2{,}352.87$ ($p < 10^{-300}$), 72-month KM persistency **93.57%** (`Two year`) vs. **12.90%** (`Month-to-month`).
  - `Payment Method`: **`Electronic check` exhibits the highest churn at 45.29%** ($S_{72} = 29.45\\%$) versus automatic bank transfer (`16.71%`), automatic credit card (`15.24%`), and mailed check (`19.11%`); Log-Rank $\chi^2 = 865.24$ ($p = 3.07 \times 10^{-187}$).
- **Portfolio Kaplan–Meier Persistency:** $\hat{S}(12) = 84.32\\%$, $\hat{S}(24) = 78.87\\%$, $\hat{S}(60) = 66.44\\%$, $\hat{S}(72) = 59.28\\%$, with a pronounced Month-1 exit spike ($\hat{q}_1 = 5.40\\%$).

### 5-Fold Stratified CV & Held-Out Test Benchmarks (Active Portfolio Regime, $n_{\text{test}} = 1{,}409$)

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC [95% CI] | PR-AUC | Top-Decile Lift | Brier Score | Calib. Slope | Spiegelhalter $p$ | EMPC (`CLV=$740`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **XGBoost (Selected)** | **0.8647 ± 0.0129** | 0.8534 [0.8324, 0.8724] | 0.6707 | **2.912×** | **0.1331** | **1.0248** | **0.8856** | \$31.56 / cust |
| XGBoost Calibrated | — | **0.8546** [0.8331, 0.8734] | **0.6759** | 2.886× | 0.1345 | 0.9677 | 0.2561 | \$31.59 / cust |
| Random Forest | 0.8601 ± 0.0113 | 0.8535 [0.8323, 0.8728] | 0.6657 | 2.752× | 0.1336 | 1.1848 | 0.0377 | **\$32.14 / cust** |
| Logistic Regression | 0.8577 ± 0.0142 | 0.8458 [0.8246, 0.8660] | 0.6407 | 2.859× | 0.1371 | 0.9147 | 0.1128 | \$30.97 / cust |

- **Cohort Acquisition-Time Regime (excludes `Tenure Months`):** `XGBoost` retains **0.8330** test ROC-AUC (Brier `0.1426`, Spiegelhalter $p = 0.2547$).
- **Cox PH Survival & Actuarial CLV:** Penalised Cox PH on cohort covariates achieves **Harrell's C-index = 0.8689 (train) / 0.8545 (held-out test)**, with `Two year` ($\text{HR} = 0.195$), `One year` ($\text{HR} = 0.331$), `Dependents = Yes` ($\text{HR} = 0.446$), and `Electronic check` ($\text{HR} = 1.672$) as top hazard drivers. Across the $1{,}035$ active held-out subscribers, discounted 24-month actuarial CLV averages **$\$735.66$** (median **$\$741.09$**).
- **Retention Campaign Economics (Held-Out Test, `CLV = $740`, $d = \$60$, $f = \$15$, $\mathbb{E}[\gamma] = 0.30$):** Base-case EMPC is **$\$26.94$ / customer** at an expected optimal targeting fraction of **37.8%** (deterministic MPC peak $\$26.11$ / customer at cutoff $p^* = 0.274$). Individualised CLV-weighted targeting across the $1{,}035$ active held-out accounts targets **264 subscribers (25.5%)** for an expected net retention gain of **$\$16{,}769.28$** ($\$16.20$ per active customer).

---

## Repository Structure

```
├── data/
│   └── Telco_customer_churn.xlsx   # Source IBM California Telco dataset (7,043 rows)
├── scripts/
│   ├── preprocessing.py            # Cleaning, TelcoServiceCleaner, leakage guard & encoders
│   ├── survival.py                 # Kaplan-Meier, Log-Rank, Cox PH & discounted 24m CLV
│   ├── metrics.py                  # DeLong, Spiegelhalter, Lift, Verbraken EMPC & individual EV
│   └── churn_model.py              # 5-fold CV pipelines, SHAP & artifact persistence
├── notebooks/
│   ├── 01_EDA.ipynb                # Executed EDA, VIF check, leakage audit & KM survival
│   └── 02_Modeling.ipynb           # Executed CV/test benchmarks, Cox PH, EMPC & SHAP
├── dashboard/
│   ├── README.md                   # Dashboard launch instructions
│   └── streamlit_app.py            # 4-page actuarial survival, scoring & EMPC simulator app
├── models/
│   ├── churn_pipeline.joblib       # Persisted winning scikit-learn Pipeline
│   └── model_metadata.json         # Verified CV, test & Cox PH metrics
├── tests/
│   └── test_churn.py               # Automated unit & integration tests
└── requirements.txt                # Python dependencies
```

---

## Setup & Usage

1. Clone and install dependencies:
   ```bash
   git clone https://github.com/hosseinmang/Customer-Churn-Prediction.git
   cd Customer-Churn-Prediction
   pip install -r requirements.txt
   ```
2. Run the automated test suite:
   ```bash
   python -m pytest -v
   ```
3. Re-execute the analysis and modelling notebooks:
   ```bash
   python -m nbconvert --to notebook --execute --inplace notebooks/01_EDA.ipynb
   python -m nbconvert --to notebook --execute --inplace notebooks/02_Modeling.ipynb
   ```
4. Launch the interactive Streamlit analytics & EMPC dashboard:
   ```bash
   streamlit run dashboard/streamlit_app.py
   ```

---

## Peer-Reviewed References
- Verbeke, W., Dejaeger, K., Martens, D., Hur, J., & Baesens, B. (2012). New insights into churn prediction in the telecommunication sector: A profit-driven data mining approach. *EJOR*, 218(1), 211–229.
- Verbraken, T., Verbeke, W., & Baesens, B. (2013). A Novel Profit Maximizing Metric for Measuring Classification Performance of Customer Churn Prediction Models. *IEEE TKDE*, 25(5), 961–973.
- Lemmens, A., & Gupta, S. (2020). Managing Churn to Maximize Profits. *Marketing Science*, 39(5), 956–973.
- Eling, M., & Kochanski, M. (2013). Research on lapse in life insurance: what has been done and what needs to be done. *Journal of Risk Finance*, 14(4), 392–413.
- Cox, D. R. (1972). Regression Models and Life-Tables. *JRSS Series B*, 34(2), 187–202.
- Van Calster, B., et al. (2019). Calibration: the Achilles heel of predictive analytics. *BMC Medicine*, 17(1), 230.
- DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated ROC curves. *Biometrics*, 44(3), 837–845.
- Spiegelhalter, D. J. (1986). Probabilistic prediction in patient management and clinical trials. *Statistics in Medicine*, 5(5), 421–433.

## License
MIT License.
