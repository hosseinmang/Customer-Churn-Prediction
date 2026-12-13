"""Interactive Streamlit dashboard for Telco Churn, Actuarial Survival & EMP Retention."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from statsmodels.stats.proportion import proportion_confint

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.metrics import compute_empc, compute_individual_retention_ev
from scripts.preprocessing import (
    ACTIVE_PORTFOLIO_FEATURES,
    ADDON_SERVICE_COLS,
    load_and_clean_telco_data,
)
from scripts.survival import kaplan_meier_curve, logrank_test_groups


def compute_portfolio_kpis(
    df: pd.DataFrame, active_probs: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Compute exact portfolio KPIs without using leaking Churn Score."""
    n_total = len(df)
    churn_mask = df["Churn Value"] == 1
    active_mask = ~churn_mask
    total_mrr = float(df["Monthly Charges"].sum())
    realized_churn_mrr = float(df.loc[churn_mask, "Monthly Charges"].sum())
    active_mrr = float(df.loc[active_mask, "Monthly Charges"].sum())
    expected_active_mrr_at_risk = (
        float(np.sum(active_probs * df.loc[active_mask, "Monthly Charges"].to_numpy()))
        if active_probs is not None
        else float("nan")
    )
    return {
        "n_total": float(n_total),
        "n_churned": float(churn_mask.sum()),
        "n_active": float(active_mask.sum()),
        "churn_rate": float(df["Churn Value"].mean()),
        "avg_tenure_months": float(df["Tenure Months"].mean()),
        "total_mrr": total_mrr,
        "realized_churn_mrr": realized_churn_mrr,
        "active_mrr": active_mrr,
        "expected_active_mrr_at_risk": expected_active_mrr_at_risk,
    }


def build_subscriber_feature_row(
    tenure_months: int,
    monthly_charges: float,
    contract: str,
    internet_service: str,
    payment_method: str,
    online_security: str,
    dependents: str = "No",
    paperless_billing: str = "Yes",
) -> pd.DataFrame:
    """Construct a consistent single-subscriber feature DataFrame from modal defaults."""
    addon_default = "No internet service" if internet_service == "No" else "No"
    sec_val = "No internet service" if internet_service == "No" else online_security
    row: Dict[str, Any] = {
        "Tenure Months": int(tenure_months),
        "Monthly Charges": float(monthly_charges),
        "Avg_Monthly_Charge_Drift": 0.0,
        "Has_AutoPay": int("(automatic)" in payment_method),
        "Gender": "Female",
        "Senior Citizen": "No",
        "Partner": "No",
        "Dependents": dependents,
        "Phone Service": "Yes",
        "Multiple Lines": "No",
        "Internet Service": internet_service,
        "Online Security": sec_val,
        "Online Backup": addon_default,
        "Device Protection": addon_default,
        "Tech Support": addon_default,
        "Streaming TV": addon_default,
        "Streaming Movies": addon_default,
        "Contract": contract,
        "Paperless Billing": paperless_billing,
        "Payment Method": payment_method,
    }
    row["AddOn_Service_Count"] = sum(1 for col in ADDON_SERVICE_COLS if row[col] == "Yes")
    return pd.DataFrame([row])[ACTIVE_PORTFOLIO_FEATURES]


@st.cache_data
def _load_data() -> pd.DataFrame:
    return load_and_clean_telco_data(ROOT_DIR / "data" / "Telco_customer_churn.xlsx")


@st.cache_resource
def _load_artifacts() -> tuple[Any, Dict[str, Any]]:
    pipe = joblib.load(ROOT_DIR / "models" / "churn_pipeline.joblib")
    meta = json.loads((ROOT_DIR / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    return pipe, meta


def main() -> None:
    st.set_page_config(
        page_title="Telco Churn & Actuarial Persistency Analytics",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    df = _load_data()
    pipeline, metadata = _load_artifacts()

    active_mask = df["Churn Value"] == 0
    all_probs = pipeline.predict_proba(df[ACTIVE_PORTFOLIO_FEATURES])[:, 1]
    active_probs = all_probs[active_mask.to_numpy()]
    kpis = compute_portfolio_kpis(df, active_probs=active_probs)

    # Reconstruct exact held-out test indices for unbiased out-of-sample EMPC simulation
    _, idx_test = train_test_split(
        df.index.to_numpy(),
        test_size=0.2,
        stratify=df["Churn Value"].to_numpy(),
        random_state=42,
    )
    y_test = df.loc[idx_test, "Churn Value"].to_numpy()
    probs_test = all_probs[idx_test]

    st.title("Telco Customer Churn, Survival & EMP Retention Analytics")
    st.caption(
        "Dataset: IBM California Telecommunications Customer Churn (N = 7,043; 26.54% churn) | "
        "Methodology transferable to insurance policyholder lapse and subscription persistency."
    )

    page = st.sidebar.radio(
        "Navigation",
        [
            "Executive Overview",
            "Survival & Lapse Analysis",
            "Model Diagnostics & Risk Scoring",
            "EMP Retention Simulator",
        ],
    )

    if page == "Executive Overview":
        st.header("Portfolio Persistency & Revenue Exposure")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Subscribers", f"{int(kpis['n_total']):,}", f"{int(kpis['n_active']):,} active")
        c2.metric("Observed Churn Rate", f"{kpis['churn_rate']:.2%}", f"{int(kpis['n_churned']):,} churned")
        c3.metric("Realized Churned MRR", f"${kpis['realized_churn_mrr']:,.2f}", f"{kpis['realized_churn_mrr']/kpis['total_mrr']:.1%} of total MRR")
        c4.metric(
            "Expected Active MRR at Risk",
            f"${kpis['expected_active_mrr_at_risk']:,.2f}",
            f"across {int(kpis['n_active']):,} active accounts",
        )

        col1, col2 = st.columns(2)
        with col1:
            dim = st.selectbox("Segment Dimension", ["Contract", "Internet Service", "Payment Method"])
            grp = df.groupby(dim, observed=True)["Churn Value"].agg(n="count", k="sum", rate="mean").reset_index()
            lo, hi = proportion_confint(grp["k"], grp["n"], method="wilson")
            grp["rate_pct"] = 100.0 * grp["rate"]
            grp["err_lo"] = 100.0 * (grp["rate"] - lo)
            grp["err_hi"] = 100.0 * (hi - grp["rate"])
            fig = px.bar(
                grp.sort_values("rate_pct"),
                x="rate_pct",
                y=dim,
                orientation="h",
                error_x="err_hi",
                error_x_minus="err_lo",
                text=grp.sort_values("rate_pct")["rate_pct"].round(1).astype(str) + "%",
                title=f"Observed Churn Rate by {dim} (95% Wilson CI)",
                labels={"rate_pct": "Churn Rate (%)"},
                color="rate_pct",
                color_continuous_scale="RdYlGn_r",
            )
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            reasons = (
                df.loc[df["Churn Value"] == 1, "Churn Reason"]
                .value_counts()
                .head(8)
                .reset_index()
            )
            reasons.columns = ["Churn Reason", "Count"]
            reasons["Pct_of_All_Churned"] = 100.0 * reasons["Count"] / kpis["n_churned"]
            fig2 = px.bar(
                reasons.iloc[::-1],
                x="Pct_of_All_Churned",
                y="Churn Reason",
                orientation="h",
                text=reasons.iloc[::-1]["Pct_of_All_Churned"].round(1).astype(str) + "%",
                title="Top 8 Churn Reasons (% of All 1,869 Churned Subscribers)",
                labels={"Pct_of_All_Churned": "Share of Total Churned (%)"},
            )
            fig2.update_traces(textposition="outside")
            st.plotly_chart(fig2, use_container_width=True)

    elif page == "Survival & Lapse Analysis":
        st.header("Actuarial Kaplan-Meier Survival & Monthly Lapse Hazard")
        strat_col = st.selectbox("Stratify Persistency Curve By", ["Contract", "Internet Service", "Payment Method"])
        lr = logrank_test_groups(df, strat_col)
        st.info(
            f"Mantel-Haenszel Log-Rank Test ({strat_col}): chi2 = {lr['test_statistic']:,.2f}, "
            f"df = {lr['degrees_of_freedom']}, p = {lr['p_value']:.2e}"
        )

        col1, col2 = st.columns(2)
        with col1:
            fig_km = go.Figure()
            for grp in lr["summary"]["group"]:
                sub = df[df[strat_col] == grp]
                km = kaplan_meier_curve(sub["Tenure Months"], sub["Churn Value"])
                fig_km.add_trace(
                    go.Scatter(
                        x=km["tenure_month"],
                        y=km["survival_S_t"],
                        mode="lines",
                        line_shape="hv",
                        name=f"{grp} (S72={km['survival_S_t'].iloc[-1]:.1%})",
                    )
                )
            fig_km.update_layout(
                title=f"Kaplan-Meier Survival S(t) by {strat_col}",
                xaxis_title="Tenure (Months)",
                yaxis_title="Survival Probability S(t)",
                yaxis_range=[0, 1.03],
            )
            st.plotly_chart(fig_km, use_container_width=True)

        with col2:
            km_all = kaplan_meier_curve(df["Tenure Months"], df["Churn Value"])
            km_all["hazard_pct"] = 100.0 * km_all["hazard_q_t"]
            km_all["ma6_pct"] = km_all["hazard_pct"].rolling(6, min_periods=1, center=True).mean()
            fig_hz = go.Figure()
            fig_hz.add_trace(go.Bar(x=km_all["tenure_month"], y=km_all["hazard_pct"], name="Monthly q_t (%)", opacity=0.45))
            fig_hz.add_trace(go.Scatter(x=km_all["tenure_month"], y=km_all["ma6_pct"], mode="lines", name="6-Month Centered MA", line=dict(width=2.5, color="#c0392b")))
            fig_hz.update_layout(
                title="Portfolio Monthly Empirical Hazard q_t = d_t / n_t",
                xaxis_title="Tenure (Months)",
                yaxis_title="Monthly Exit Hazard (%)",
            )
            st.plotly_chart(fig_hz, use_container_width=True)

        st.subheader("Group Survival Summary")
        st.dataframe(lr["summary"].style.format({"crude_churn_rate": "{:.2%}", "km_S_24m": "{:.2%}", "km_S_72m": "{:.2%}"}), use_container_width=True)

    elif page == "Model Diagnostics & Risk Scoring":
        st.header("Leakage-Free Model Validation & Active Portfolio Risk Scoring")
        st.markdown(f"**Selected Champion Pipeline (by 5-Fold CV ROC-AUC):** `{metadata['selected_model_name']}`")

        c_df = pd.DataFrame(metadata["holdout_summary"])
        st.subheader("Held-Out Test Benchmark (n = 1,409)")
        st.dataframe(
            c_df[["model", "roc_auc", "pr_auc", "top_decile_lift", "brier", "calib_slope", "spiegelhalter_p", "empc_per_customer"]].round(4),
            use_container_width=True,
        )

        st.subheader("Active-Subscriber Calibrated Risk Distribution (Excluding Churned & Leaking Churn Score)")
        active_df = df.loc[active_mask].copy()
        active_df["Predicted_Churn_Prob"] = active_probs
        active_df["Risk_Tier"] = pd.cut(
            active_df["Predicted_Churn_Prob"],
            bins=[0.0, 0.15, 0.35, 1.0],
            labels=["Low (<15%)", "Medium (15%-35%)", "High (>=35%)"],
            include_lowest=True,
        )
        tier_tbl = (
            active_df.groupby("Risk_Tier", observed=True)
            .agg(
                active_customers=("CustomerID", "count"),
                mean_pred_prob=("Predicted_Churn_Prob", "mean"),
                active_mrr=("Monthly Charges", "sum"),
                expected_mrr_at_risk=("Monthly Charges", lambda s: float(np.sum(s * active_df.loc[s.index, "Predicted_Churn_Prob"]))),
            )
            .reset_index()
        )
        st.dataframe(tier_tbl.round(2), use_container_width=True)

        st.subheader("Interactive Single-Subscriber Risk Scorer")
        with st.form("single_scorer"):
            s1, s2, s3 = st.columns(3)
            tenure = s1.slider("Tenure Months", 0, 72, 12)
            monthly = s2.slider("Monthly Charges ($)", 18.0, 120.0, 75.0)
            contract = s3.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            internet = s1.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            pay = s2.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
            sec = s3.selectbox("Online Security", ["No", "Yes"] if internet != "No" else ["No internet service"])
            dependents = s1.selectbox("Dependents", ["No", "Yes"])
            paperless = s2.selectbox("Paperless Billing", ["Yes", "No"])
            submitted = st.form_submit_button("Score Subscriber")
            if submitted:
                sample = build_subscriber_feature_row(
                    tenure_months=tenure,
                    monthly_charges=monthly,
                    contract=contract,
                    internet_service=internet,
                    payment_method=pay,
                    online_security=sec,
                    dependents=dependents,
                    paperless_billing=paperless,
                )
                prob = float(pipeline.predict_proba(sample)[0, 1])
                st.success(f"Predicted Churn Probability: **{prob:.2%}**")

    else:
        st.header("Verbraken et al. (2013) Expected Maximum Profit Simulator")
        st.caption("Out-of-sample EMPC evaluated strictly on the held-out test split (n = 1,409).")
        c1, c2, c3, c4 = st.columns(4)
        clv_val = c1.slider("Assumed Remaining CLV ($)", 300.0, 1500.0, 740.0, step=20.0)
        d_val = c2.slider("Retention Incentive d ($)", 10.0, 150.0, 60.0, step=5.0)
        f_val = c3.slider("Contact Cost f ($)", 2.0, 40.0, 15.0, step=1.0)
        gamma_mean = c4.slider("Expected Save Rate E[gamma]", 0.10, 0.60, 0.30, step=0.05)

        alpha_g = 20.0 * gamma_mean
        beta_g = 20.0 * (1.0 - gamma_mean)
        empc_res = compute_empc(
            y_test,
            probs_test,
            clv=clv_val,
            incentive_cost=d_val,
            contact_cost=f_val,
            gamma_alpha=alpha_g,
            gamma_beta=beta_g,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Held-Out EMPC (Beta Save Rate)", f"${empc_res['empc_per_customer']:.2f} / cust")
        m2.metric("Expected Optimal Target Fraction", f"{empc_res['empc_optimal_fraction']:.1%}")
        m3.metric("Deterministic Peak Profit (at E[gamma])", f"${empc_res['mpc_at_mean_gamma']:.2f} / cust", f"cutoff p* = {empc_res['mpc_optimal_threshold']:.3f}")

        cdf = empc_res["profit_curve"].sort_values("target_fraction")
        fig_emp = px.line(
            cdf,
            x="target_fraction",
            y="profit_per_customer_at_mean_gamma",
            title="Out-of-Sample Retention Profit Curve (Held-Out Test Set, n = 1,409)",
            labels={"target_fraction": "Fraction of Portfolio Targeted", "profit_per_customer_at_mean_gamma": "Expected Profit / Customer ($)"},
        )
        fig_emp.add_hline(y=0.0, line_dash="dash", line_color="black")
        st.plotly_chart(fig_emp, use_container_width=True)

        ev_active = compute_individual_retention_ev(
            active_probs,
            np.full_like(active_probs, clv_val),
            gamma=gamma_mean,
            incentive_cost=d_val,
            contact_cost=f_val,
        )
        st.info(
            f"Applying positive-EV targeting to the **{int(kpis['n_active']):,} currently active** subscribers "
            f"selects **{ev_active['n_targeted']:,} accounts ({ev_active['target_fraction']:.1%})**, generating an "
            f"expected net retention gain of **${ev_active['total_expected_net_profit']:,.2f}** "
            f"(${ev_active['mean_expected_net_profit_per_cust']:.2f} per active subscriber)."
        )


if __name__ == "__main__":
    main()
