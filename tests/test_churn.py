"""Unit and integration tests for Customer-Churn-Prediction."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from dashboard.streamlit_app import build_subscriber_feature_row, compute_portfolio_kpis
from scripts.churn_model import evaluate_churn_models
from scripts.metrics import compute_empc, compute_individual_retention_ev, delong_roc_test
from scripts.preprocessing import (
    ACTIVE_PORTFOLIO_FEATURES,
    COHORT_ACQUISITION_FEATURES,
    LEAKAGE_AND_ID_COLS,
    load_and_clean_telco_data,
)
from scripts.survival import (
    compute_actuarial_clv,
    fit_cox_ph_model,
    kaplan_meier_curve,
    logrank_test_groups,
    predict_conditional_survival_matrix,
)


def test_data_cleaning_whitespace_and_no_leakage():
    df = load_and_clean_telco_data()
    assert df.shape[0] == 7043
    model_cols = list(dict.fromkeys(ACTIVE_PORTFOLIO_FEATURES + ["Total Charges", "Churn Value"]))
    assert int(df[model_cols].isna().sum().sum()) == 0
    assert int(df["Churn Reason"].isna().sum()) == int((df["Churn Value"] == 0).sum())
    assert (df.loc[df["Tenure Months"] == 0, "Total Charges"] == 0.0).all()
    assert pytest.approx(1869 / 7043, abs=1e-9) == float(df["Churn Value"].mean())

    for leak_col in LEAKAGE_AND_ID_COLS:
        assert leak_col not in ACTIVE_PORTFOLIO_FEATURES
        assert leak_col not in COHORT_ACQUISITION_FEATURES
    assert "Tenure Months" not in COHORT_ACQUISITION_FEATURES


def test_kaplan_meier_and_logrank_properties():
    df = load_and_clean_telco_data()
    km = kaplan_meier_curve(df["Tenure Months"], df["Churn Value"])
    s = km["survival_S_t"].to_numpy()
    assert np.all(np.diff(s) <= 1e-12)
    assert np.all((s >= 0.0) & (s <= 1.0))
    assert np.all(km["ci_lower"] <= km["survival_S_t"] + 1e-12)
    assert np.all(km["ci_upper"] >= km["survival_S_t"] - 1e-12)

    lr = logrank_test_groups(df, "Contract")
    assert lr["p_value"] < 1e-50
    s72_map = dict(zip(lr["summary"]["group"], lr["summary"]["km_S_72m"]))
    assert s72_map["Two year"] > s72_map["One year"] > s72_map["Month-to-month"]


def test_cox_ph_and_actuarial_clv():
    df = load_and_clean_telco_data()
    df_tr, df_te = train_test_split(
        df, test_size=0.25, stratify=df["Churn Value"], random_state=42
    )
    cox = fit_cox_ph_model(df_tr, df_te, penalizer=0.05)
    assert cox["test_concordance"] > 0.78

    active_te = df_te[df_te["Churn Value"] == 0].iloc[:50]
    cond_s = predict_conditional_survival_matrix(cox, active_te, horizon_months=24)
    assert cond_s.shape == (len(active_te), 24)
    assert np.all((cond_s >= 0.0) & (cond_s <= 1.0))
    clv = compute_actuarial_clv(active_te, cond_s, margin=0.65, annual_discount_rate=0.10)
    assert np.all(clv > 0.0)


def test_empc_and_retention_economics_monotonicity():
    rng = np.random.default_rng(42)
    p = rng.uniform(0.05, 0.85, size=600)
    y = rng.binomial(1, p)

    empc_low_cost = compute_empc(y, p, clv=740.0, incentive_cost=40.0, contact_cost=10.0)
    empc_high_cost = compute_empc(y, p, clv=740.0, incentive_cost=90.0, contact_cost=25.0)
    assert empc_low_cost["empc_per_customer"] >= empc_high_cost["empc_per_customer"]
    assert 0.0 <= empc_low_cost["empc_optimal_fraction"] <= 1.0

    ev = compute_individual_retention_ev(
        p, np.full_like(p, 740.0), gamma=0.30, incentive_cost=60.0, contact_cost=15.0
    )
    assert ev["total_expected_net_profit"] >= 0.0

    same = delong_roc_test(y, p, p)
    assert same["p_value"] == 1.0


def test_pipeline_smoke_artifacts_and_dashboard_helpers():
    df = load_and_clean_telco_data()
    _, df_sub = train_test_split(
        df, test_size=1500, stratify=df["Churn Value"], random_state=42
    )
    res = evaluate_churn_models(df_sub.copy(), regime="active", n_splits=3, clv_empc=740.0)
    assert (res["holdout_summary"]["roc_auc"] > 0.78).all()

    active_probs = np.full(int((df["Churn Value"] == 0).sum()), 0.20)
    kpis = compute_portfolio_kpis(df, active_probs=active_probs)
    assert pytest.approx(kpis["realized_churn_mrr"], abs=1e-6) == float(
        df.loc[df["Churn Value"] == 1, "Monthly Charges"].sum()
    )
    assert kpis["expected_active_mrr_at_risk"] > 0.0

    root = Path(__file__).resolve().parent.parent
    pipe_path = root / "models" / "churn_pipeline.joblib"
    meta_path = root / "models" / "model_metadata.json"
    if pipe_path.exists() and meta_path.exists():
        pipe = joblib.load(pipe_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert "selected_model_name" in meta
        row = build_subscriber_feature_row(
            tenure_months=6,
            monthly_charges=85.0,
            contract="Month-to-month",
            internet_service="Fiber optic",
            payment_method="Electronic check",
            online_security="No",
        )
        p_single = float(pipe.predict_proba(row)[0, 1])
        assert 0.0 < p_single < 1.0
        row_no_net = build_subscriber_feature_row(
            tenure_months=6,
            monthly_charges=20.0,
            contract="Two year",
            internet_service="No",
            payment_method="Bank transfer (automatic)",
            online_security="No",
        )
        assert row_no_net["Online Security"].iloc[0] == "No internet service"
        assert int(row_no_net["AddOn_Service_Count"].iloc[0]) == 0
