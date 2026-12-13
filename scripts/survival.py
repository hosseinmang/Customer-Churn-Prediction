"""Actuarial survival, persistency, Cox PH hazard, and discounted CLV calculations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import multivariate_logrank_test
from lifelines.utils import concordance_index
from scipy.stats import norm

from scripts.preprocessing import (
    COX_COHORT_FEATURES,
    COX_NUMERIC_COLS,
    DEMOGRAPHIC_COLS,
    SERVICE_AND_CONTRACT_COLS,
    build_preprocessor,
)


def kaplan_meier_curve(
    durations: np.ndarray | pd.Series,
    events: np.ndarray | pd.Series,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compute Kaplan-Meier survival S(t) with Greenwood log-log CIs and discrete hazard q_t."""
    t_arr = np.asarray(durations, dtype=int)
    e_arr = np.asarray(events, dtype=int)
    t_max = int(t_arr.max())
    z = float(norm.ppf(1.0 - alpha / 2.0))

    rows: List[Dict[str, float]] = []
    surv = 1.0
    greenwood_sum = 0.0

    for t in range(0, t_max + 1):
        at_risk = int((t_arr >= t).sum())
        exits = int(((t_arr == t) & (e_arr == 1)).sum())
        censored = int(((t_arr == t) & (e_arr == 0)).sum())
        q_t = (exits / at_risk) if at_risk > 0 else 0.0
        surv *= 1.0 - q_t

        if exits > 0 and at_risk > exits:
            greenwood_sum += exits / (at_risk * (at_risk - exits))

        if 0.0 < surv < 1.0 and greenwood_sum > 0.0:
            se_loglog = float(np.sqrt(greenwood_sum) / abs(np.log(surv)))
            ci_low = float(surv ** np.exp(z * se_loglog))
            ci_high = float(surv ** np.exp(-z * se_loglog))
        else:
            ci_low = float(surv)
            ci_high = float(surv)

        rows.append(
            {
                "tenure_month": t,
                "at_risk": at_risk,
                "events": exits,
                "censored": censored,
                "hazard_q_t": float(q_t),
                "survival_S_t": float(surv),
                "ci_lower": min(ci_low, surv),
                "ci_upper": max(ci_high, surv),
            }
        )

    km_df = pd.DataFrame(rows)
    # Restricted curtate remaining expected lifetime within [0, t_max]
    s_vals = km_df["survival_S_t"].to_numpy()
    curtate = np.zeros(len(s_vals), dtype=float)
    for idx in range(len(s_vals)):
        if s_vals[idx] > 0.0 and idx + 1 < len(s_vals):
            curtate[idx] = float(s_vals[idx + 1 :].sum() / s_vals[idx])
    km_df["restricted_expected_rem_months"] = curtate
    return km_df


def logrank_test_groups(
    df: pd.DataFrame,
    group_col: str,
    duration_col: str = "Tenure Months",
    event_col: str = "Churn Value",
) -> Dict[str, Any]:
    """Run K-group Mantel-Haenszel Log-Rank test and summarize group persistence."""
    res = multivariate_logrank_test(df[duration_col], df[group_col], df[event_col])
    summary_rows = []
    for grp, sub in df.groupby(group_col, observed=True):
        km = kaplan_meier_curve(sub[duration_col], sub[event_col])
        s24 = float(km.loc[km["tenure_month"] == min(24, int(km["tenure_month"].max())), "survival_S_t"].iloc[0])
        s72 = float(km["survival_S_t"].iloc[-1])
        summary_rows.append(
            {
                "group": str(grp),
                "n_obs": len(sub),
                "events": int(sub[event_col].sum()),
                "crude_churn_rate": float(sub[event_col].mean()),
                "km_S_24m": s24,
                "km_S_72m": s72,
            }
        )
    return {
        "group_col": group_col,
        "test_statistic": float(res.test_statistic),
        "degrees_of_freedom": int(res.degrees_of_freedom),
        "p_value": float(res.p_value),
        "summary": pd.DataFrame(summary_rows).sort_values("km_S_72m", ascending=False).reset_index(drop=True),
    }


def fit_cox_ph_model(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    duration_col: str = "Tenure Months",
    event_col: str = "Churn Value",
    penalizer: float = 0.05,
) -> Dict[str, Any]:
    """Fit a leakage-free penalised Cox Proportional Hazards model on cohort covariates."""
    cols = list(feature_cols) if feature_cols is not None else list(COX_COHORT_FEATURES)
    num_cols = [c for c in COX_NUMERIC_COLS if c in cols]
    cat_cols = [c for c in DEMOGRAPHIC_COLS + SERVICE_AND_CONTRACT_COLS if c in cols]

    prep = build_preprocessor(num_cols, cat_cols)
    X_tr = prep.fit_transform(df_train[cols])
    X_te = prep.transform(df_test[cols])
    feat_names = list(prep.named_steps["encode"].get_feature_names_out())

    cox_tr = pd.DataFrame(X_tr, columns=feat_names, index=df_train.index)
    cox_tr[duration_col] = df_train[duration_col].to_numpy(dtype=float)
    cox_tr[event_col] = df_train[event_col].to_numpy(dtype=int)

    cox_te = pd.DataFrame(X_te, columns=feat_names, index=df_test.index)
    cox_te[duration_col] = df_test[duration_col].to_numpy(dtype=float)
    cox_te[event_col] = df_test[event_col].to_numpy(dtype=int)

    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(cox_tr, duration_col=duration_col, event_col=event_col)

    hr_df = cph.summary[
        ["coef", "exp(coef)", "se(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "z", "p"]
    ].rename(
        columns={
            "exp(coef)": "hazard_ratio",
            "se(coef)": "se_coef",
            "exp(coef) lower 95%": "hr_ci_lower",
            "exp(coef) upper 95%": "hr_ci_upper",
            "p": "p_value",
        }
    )
    hr_df = hr_df.reset_index().rename(columns={"covariate": "feature"})

    # Held-out Harrell's C-index (negative partial hazard -> higher survival concordance)
    risk_tr = cph.predict_partial_hazard(cox_tr).to_numpy().ravel()
    risk_te = cph.predict_partial_hazard(cox_te).to_numpy().ravel()
    c_train = float(concordance_index(cox_tr[duration_col], -risk_tr, cox_tr[event_col]))
    c_test = float(concordance_index(cox_te[duration_col], -risk_te, cox_te[event_col]))

    # Proportional Hazards diagnostics via Schoenfeld residuals
    from lifelines.statistics import proportional_hazard_test

    ph_res = proportional_hazard_test(cph, cox_tr, time_transform="rank")
    ph_summary = ph_res.summary.reset_index().rename(columns={"index": "feature"})

    return {
        "feature_cols": cols,
        "preprocessor": prep,
        "encoded_feature_names": feat_names,
        "cph": cph,
        "hazard_ratios": hr_df.sort_values("p_value").reset_index(drop=True),
        "train_concordance": c_train,
        "test_concordance": c_test,
        "ph_diagnostics": ph_summary,
    }


def predict_conditional_survival_matrix(
    cox_res: Dict[str, Any],
    df_customers: pd.DataFrame,
    horizon_months: int = 24,
    duration_col: str = "Tenure Months",
) -> np.ndarray:
    """Predict conditional survival S(t_i + k | t_i) for k = 1..horizon_months.

    For t_i + k beyond the maximum observed study duration T_max = 72, extrapolates
    exponentially using the customer's tail monthly hazard from months 48..72.
    """
    cols = cox_res["feature_cols"]
    prep = cox_res["preprocessor"]
    cph: CoxPHFitter = cox_res["cph"]
    feat_names = cox_res["encoded_feature_names"]

    X_enc = pd.DataFrame(
        prep.transform(df_customers[cols]), columns=feat_names, index=df_customers.index
    )
    # Full survival table: rows = timeline times (0..72), cols = customer indices
    surv_full = cph.predict_survival_function(X_enc)
    timeline = surv_full.index.to_numpy(dtype=float)
    t_max = float(timeline[-1])
    s_mat = surv_full.to_numpy(dtype=float)  # shape (T, N)

    # Estimate per-customer tail monthly hazard between t=48 and t_max
    idx_48 = int(np.searchsorted(timeline, 48.0))
    dt_tail = max(t_max - timeline[idx_48], 1.0)
    tail_hazard = np.maximum(
        -np.log(np.clip(s_mat[-1, :], 1e-6, 1.0) / np.clip(s_mat[idx_48, :], 1e-6, 1.0)) / dt_tail,
        1e-4,
    )

    def _interp_surv(t_query: np.ndarray, cust_idx: int) -> np.ndarray:
        vals = np.empty_like(t_query, dtype=float)
        in_range = t_query <= t_max
        vals[in_range] = np.interp(t_query[in_range], timeline, s_mat[:, cust_idx])
        if (~in_range).any():
            vals[~in_range] = s_mat[-1, cust_idx] * np.exp(
                -tail_hazard[cust_idx] * (t_query[~in_range] - t_max)
            )
        return np.clip(vals, 1e-6, 1.0)

    n_cust = len(df_customers)
    tenures = df_customers[duration_col].to_numpy(dtype=float)
    cond_surv = np.empty((n_cust, horizon_months), dtype=float)
    ks = np.arange(1, horizon_months + 1, dtype=float)

    for i in range(n_cust):
        s_now = float(_interp_surv(np.array([tenures[i]]), i)[0])
        s_future = _interp_surv(tenures[i] + ks, i)
        cond_surv[i, :] = np.clip(s_future / max(s_now, 1e-6), 0.0, 1.0)

    return cond_surv


def compute_actuarial_clv(
    df_customers: pd.DataFrame,
    cond_surv_matrix: np.ndarray,
    margin: float = 0.65,
    annual_discount_rate: float = 0.10,
) -> np.ndarray:
    """Compute discounted expected gross-margin remaining CLV over the conditional horizon.

    CLV_i = sum_{k=1}^H S_i(t_i + k | t_i) * (margin * MonthlyCharges_i) * (1 + r_m)^(-k)
    where r_m = (1 + annual_discount_rate)^(1/12) - 1.
    """
    horizon = cond_surv_matrix.shape[1]
    r_m = (1.0 + annual_discount_rate) ** (1.0 / 12.0) - 1.0
    discounts = (1.0 + r_m) ** (-np.arange(1, horizon + 1, dtype=float))
    expected_persisted_months = cond_surv_matrix @ discounts
    monthly_gross_margin = margin * df_customers["Monthly Charges"].to_numpy(dtype=float)
    return monthly_gross_margin * expected_persisted_months
