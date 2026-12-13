"""Data loading, schema validation, and leakage-free preprocessing for IBM Telco Churn."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "Telco_customer_churn.xlsx"
TARGET_COL = "Churn Value"

# Columns that must NEVER enter predictive models (identifiers, geographic constants,
# post-hoc target proxies, or IBM's synthetic Churn Score / undocumented CLTV).
LEAKAGE_AND_ID_COLS: List[str] = [
    "CustomerID",
    "Count",
    "Country",
    "State",
    "City",
    "Zip Code",
    "Lat Long",
    "Latitude",
    "Longitude",
    "Churn Label",
    "Churn Score",
    "Churn Reason",
    "CLTV",
]

DEMOGRAPHIC_COLS: List[str] = [
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents",
]

SERVICE_AND_CONTRACT_COLS: List[str] = [
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Contract",
    "Paperless Billing",
    "Payment Method",
]

ADDON_SERVICE_COLS: List[str] = [
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
]

ACTIVE_NUMERIC_COLS: List[str] = [
    "Tenure Months",
    "Monthly Charges",
    "Avg_Monthly_Charge_Drift",
    "AddOn_Service_Count",
    "Has_AutoPay",
]

COHORT_NUMERIC_COLS: List[str] = [
    "Monthly Charges",
    "AddOn_Service_Count",
    "Has_AutoPay",
]

ACTIVE_PORTFOLIO_FEATURES: List[str] = (
    ACTIVE_NUMERIC_COLS + DEMOGRAPHIC_COLS + SERVICE_AND_CONTRACT_COLS
)

# Strictly time-zero / contract-level features excluding attained tenure (for survival & cohort analysis)
COHORT_ACQUISITION_FEATURES: List[str] = (
    COHORT_NUMERIC_COLS + DEMOGRAPHIC_COLS + SERVICE_AND_CONTRACT_COLS
)

# Full-rank subset for Cox PH regression (omits aggregate sums AddOn_Service_Count & Has_AutoPay
# that are exact linear combinations of the individual service and payment dummies).
COX_NUMERIC_COLS: List[str] = ["Monthly Charges"]
COX_COHORT_FEATURES: List[str] = COX_NUMERIC_COLS + DEMOGRAPHIC_COLS + SERVICE_AND_CONTRACT_COLS


class TelcoServiceCleaner(BaseEstimator, TransformerMixin):
    """Collapse redundant 'No internet service' / 'No phone service' strings to 'No'.

    Because 'Internet Service' and 'Phone Service' already encode service absence,
    collapsing nested sub-service labels removes 7 exact collinear dummy columns.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "TelcoServiceCleaner":
        self.feature_names_in_ = list(pd.DataFrame(X).columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(X).copy()
        cols_to_clean = ["Multiple Lines"] + ADDON_SERVICE_COLS
        for col in cols_to_clean:
            if col in out.columns:
                out[col] = out[col].replace(
                    {"No internet service": "No", "No phone service": "No"}
                )
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.feature_names_in_, dtype=object)


def load_and_clean_telco_data(path: Optional[Path | str] = None) -> pd.DataFrame:
    """Load the IBM California Telco dataset preserving honest domain columns.

    Fixes:
    - Strips whitespace in Total Charges and coerces to float; verifies all 11 blanks
      correspond to Tenure Months == 0 and imputes 0.0.
    - Engineers zero-leakage row-wise features (AddOn_Service_Count, Has_AutoPay,
      Avg_Monthly_Charge_Drift) to avoid raw Total Charges multicollinearity.
    """
    xlsx_path = Path(path) if path is not None else DATA_PATH
    df = pd.read_excel(xlsx_path).copy()

    raw_tc = df["Total Charges"].astype(str).str.strip()
    tc_num = pd.to_numeric(raw_tc.replace("", np.nan), errors="coerce")
    nan_mask = tc_num.isna()
    if nan_mask.any():
        bad_tenures = df.loc[nan_mask, "Tenure Months"]
        if (bad_tenures > 0).any():
            raise ValueError("Found missing Total Charges for customers with Tenure Months > 0")
        tc_num = tc_num.fillna(0.0)

    df["Total Charges"] = tc_num.astype(float)
    df["Monthly Charges"] = pd.to_numeric(df["Monthly Charges"], errors="raise").astype(float)
    df["Tenure Months"] = pd.to_numeric(df["Tenure Months"], errors="raise").astype(int)
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="raise").astype(int)

    if not set(df[TARGET_COL].unique()).issubset({0, 1}):
        raise ValueError("Churn Value must be binary {0, 1}")

    df["AddOn_Service_Count"] = (df[ADDON_SERVICE_COLS] == "Yes").sum(axis=1).astype(int)
    df["Has_AutoPay"] = (
        df["Payment Method"].astype(str).str.contains("(automatic)", regex=False).astype(int)
    )
    df["Avg_Monthly_Charge_Drift"] = np.where(
        df["Tenure Months"] > 0,
        (df["Total Charges"] / np.maximum(df["Tenure Months"], 1)) - df["Monthly Charges"],
        0.0,
    ).astype(float)

    return df


def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> Pipeline:
    """Create a leakage-free Pipeline step cleaning redundant labels and encoding features."""
    ct = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(numeric_cols)),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                list(categorical_cols),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(steps=[("clean_services", TelcoServiceCleaner()), ("encode", ct)])
