"""Leakage-free churn modelling pipelines, CV tuning, SHAP explainability, and artifact export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from scripts.metrics import compute_empc, evaluate_binary_model
from scripts.preprocessing import (
    ACTIVE_NUMERIC_COLS,
    ACTIVE_PORTFOLIO_FEATURES,
    COHORT_ACQUISITION_FEATURES,
    COHORT_NUMERIC_COLS,
    DEMOGRAPHIC_COLS,
    SERVICE_AND_CONTRACT_COLS,
    TARGET_COL,
    build_preprocessor,
)


class SklearnXGBClassifier(XGBClassifier):
    """XGBClassifier subclass compatible with scikit-learn >= 1.6 estimator tags."""

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags


def _build_model_specs(
    numeric_cols: List[str],
    categorical_cols: List[str],
    random_state: int = 42,
) -> Dict[str, Tuple[Pipeline, Dict[str, Any]]]:
    lr_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessor(numeric_cols, categorical_cols)),
            ("clf", LogisticRegression(max_iter=2000, random_state=random_state)),
        ]
    )
    rf_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessor(numeric_cols, categorical_cols)),
            ("clf", RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=1)),
        ]
    )
    xgb_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessor(numeric_cols, categorical_cols)),
            (
                "clf",
                SklearnXGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )

    return {
        "Logistic_Regression": (lr_pipe, {"clf__C": [0.05, 0.1, 0.5, 1.0, 5.0]}),
        "Random_Forest": (
            rf_pipe,
            {"clf__max_depth": [6, 8, 10], "clf__min_samples_leaf": [5, 15]},
        ),
        "XGBoost": (
            xgb_pipe,
            {
                "clf__max_depth": [2, 3, 4],
                "clf__learning_rate": [0.03, 0.08],
                "clf__n_estimators": [120, 220],
                "clf__reg_lambda": [1.0, 5.0],
            },
        ),
    }


def evaluate_churn_models(
    df: pd.DataFrame,
    regime: str = "active",
    test_size: float = 0.2,
    random_state: int = 42,
    n_splits: int = 5,
    clv_empc: float = 1000.0,
) -> Dict[str, Any]:
    """Tune, cross-validate, and evaluate churn models strictly without data leakage."""
    if regime == "active":
        feature_cols = list(ACTIVE_PORTFOLIO_FEATURES)
        num_cols = list(ACTIVE_NUMERIC_COLS)
    elif regime == "cohort":
        feature_cols = list(COHORT_ACQUISITION_FEATURES)
        num_cols = list(COHORT_NUMERIC_COLS)
    else:
        raise ValueError("regime must be 'active' or 'cohort'")

    cat_cols = list(DEMOGRAPHIC_COLS + SERVICE_AND_CONTRACT_COLS)
    X = df[feature_cols].copy()
    y = df[TARGET_COL].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index.to_numpy(), test_size=test_size, stratify=y, random_state=random_state
    )

    specs = _build_model_specs(num_cols, cat_cols, random_state=random_state)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    fitted_models: Dict[str, Any] = {}
    best_params: Dict[str, Dict[str, Any]] = {}
    cv_rows: List[Dict[str, Any]] = []
    holdout_rows: List[Dict[str, Any]] = []
    test_probs: Dict[str, np.ndarray] = {}

    for name, (pipe, grid) in specs.items():
        gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=1, refit=True)
        gs.fit(X_train, y_train)
        best_est = gs.best_estimator_
        fitted_models[name] = best_est
        best_params[name] = gs.best_params_

        aucs, briers, empcs = [], [], []
        for tr_i, val_i in cv.split(X_train, y_train):
            m = clone(best_est)
            m.fit(X_train.iloc[tr_i], y_train[tr_i])
            p_val = m.predict_proba(X_train.iloc[val_i])[:, 1]
            y_val = y_train[val_i]
            aucs.append(float(roc_auc_score(y_val, p_val)))
            briers.append(float(brier_score_loss(y_val, p_val)))
            empcs.append(float(compute_empc(y_val, p_val, clv=clv_empc)["empc_per_customer"]))

        cv_rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": float(np.mean(aucs)),
                "cv_roc_auc_sd": float(np.std(aucs, ddof=1)),
                "cv_brier_mean": float(np.mean(briers)),
                "cv_empc_mean": float(np.mean(empcs)),
            }
        )

        p_test = best_est.predict_proba(X_test)[:, 1]
        test_probs[name] = p_test
        holdout_rows.append(
            {"model": name, **evaluate_binary_model(y_test, p_test, clv_empc=clv_empc)}
        )

    # Calibrated XGBoost challenger (sigmoid calibration fit strictly inside X_train CV folds)
    cal_xgb = CalibratedClassifierCV(estimator=fitted_models["XGBoost"], method="sigmoid", cv=cv)
    cal_xgb.fit(X_train, y_train)
    fitted_models["XGBoost_Calibrated"] = cal_xgb
    p_cal = cal_xgb.predict_proba(X_test)[:, 1]
    test_probs["XGBoost_Calibrated"] = p_cal
    holdout_rows.append(
        {"model": "XGBoost_Calibrated", **evaluate_binary_model(y_test, p_cal, clv_empc=clv_empc)}
    )

    cv_df = pd.DataFrame(cv_rows).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)
    holdout_df = pd.DataFrame(holdout_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    winner_name = str(cv_df.iloc[0]["model"])

    return {
        "regime": regime,
        "feature_cols": feature_cols,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "idx_train": idx_train,
        "idx_test": idx_test,
        "fitted_models": fitted_models,
        "best_params": best_params,
        "cv_summary": cv_df,
        "holdout_summary": holdout_df,
        "test_probs": test_probs,
        "selected_model_name": winner_name,
        "selected_model": fitted_models[winner_name],
    }


def compute_shap_explanation(fitted_model: Pipeline, X_test: pd.DataFrame) -> Dict[str, Any]:
    """Compute held-out X_test SHAP values for either linear or tree Pipeline."""
    prep = fitted_model.named_steps["prep"]
    clf = fitted_model.named_steps["clf"]
    X_trans = prep.transform(X_test)
    feat_names = list(prep.named_steps["encode"].get_feature_names_out())

    if isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, X_trans)
        shap_vals = np.asarray(explainer.shap_values(X_trans), dtype=float)
    elif isinstance(clf, XGBClassifier):
        explainer = shap.TreeExplainer(clf.get_booster())
        shap_vals = np.asarray(explainer.shap_values(X_trans), dtype=float)
    else:
        explainer = shap.TreeExplainer(clf)
        raw_vals = explainer.shap_values(X_trans)
        if isinstance(raw_vals, list):
            raw_vals = raw_vals[1]
        shap_vals = np.asarray(raw_vals, dtype=float)
        if shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]

    imp_df = (
        pd.DataFrame({"feature": feat_names, "mean_abs_shap": np.abs(shap_vals).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return {
        "shap_values": shap_vals,
        "X_test_transformed": pd.DataFrame(X_trans, columns=feat_names, index=X_test.index),
        "feature_names": feat_names,
        "importance_df": imp_df,
    }


def save_model_artifacts(
    active_res: Dict[str, Any],
    cohort_res: Optional[Dict[str, Any]] = None,
    cox_res: Optional[Dict[str, Any]] = None,
    models_dir: Optional[Path | str] = None,
) -> Tuple[Path, Path]:
    """Persist pure scikit-learn Pipeline artifact and verified JSON evaluation metadata."""
    out_dir = Path(models_dir) if models_dir is not None else Path(__file__).resolve().parent.parent / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Persist the winning calibrated-or-base pipeline (prefer Logistic/XGBoost winner from active regime)
    winner_name = active_res["selected_model_name"]
    winner_pipe = active_res["selected_model"]

    pipe_path = out_dir / "churn_pipeline.joblib"
    joblib.dump(winner_pipe, pipe_path)

    meta: Dict[str, Any] = {
        "selected_model_name": winner_name,
        "feature_cols": active_res["feature_cols"],
        "best_params": active_res["best_params"],
        "cv_summary": active_res["cv_summary"].to_dict(orient="records"),
        "holdout_summary": active_res["holdout_summary"].to_dict(orient="records"),
    }
    if cohort_res is not None:
        meta["cohort_selected_model"] = cohort_res["selected_model_name"]
        meta["cohort_holdout_summary"] = cohort_res["holdout_summary"].to_dict(orient="records")
    if cox_res is not None:
        meta["cox_train_concordance"] = cox_res["train_concordance"]
        meta["cox_test_concordance"] = cox_res["test_concordance"]

    meta_path = out_dir / "model_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return pipe_path, meta_path
