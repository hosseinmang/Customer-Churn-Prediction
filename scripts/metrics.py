"""Binary evaluation, DeLong, Spiegelhalter, and Verbraken et al. (2013) EMPC metrics."""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd
from scipy.special import beta as beta_fn
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov separation between churner and non-churner score CDFs."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(np.abs(tpr - fpr)))


def _delong_structural_components(
    y_true: np.ndarray, scores: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    m, n = len(pos), len(neg)
    tz = rankdata(np.concatenate([pos, neg]), method="average")
    tx = rankdata(pos, method="average")
    ty = rankdata(neg, method="average")
    v10 = (tz[:m] - tx) / n
    v01 = 1.0 - (tz[m:] - ty) / m
    return float(np.mean(v10)), v10, v01


def delong_roc_test(
    y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray
) -> Dict[str, float]:
    """Paired DeLong, DeLong & Clarke-Pearson (1988) two-sided ROC-AUC test."""
    y = np.asarray(y_true, dtype=int)
    auc_a, v10_a, v01_a = _delong_structural_components(y, score_a)
    auc_b, v10_b, v01_b = _delong_structural_components(y, score_b)
    m, n = len(v10_a), len(v01_a)
    cov = np.cov(np.vstack([v10_a, v10_b]), ddof=1) / m + np.cov(np.vstack([v01_a, v01_b]), ddof=1) / n
    diff = auc_a - auc_b
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_diff <= 1e-15:
        return {"auc_a": auc_a, "auc_b": auc_b, "diff": diff, "se_diff": 0.0, "z_stat": 0.0, "p_value": 1.0}
    se_diff = float(np.sqrt(var_diff))
    z_stat = float(diff / se_diff)
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "diff": diff,
        "se_diff": se_diff,
        "z_stat": z_stat,
        "p_value": float(2.0 * norm.sf(abs(z_stat))),
    }


def spiegelhalter_z_test(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Exact Spiegelhalter (1986) calibration Z-test for probability forecasts."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-9, 1.0 - 1e-9)
    brier = float(np.mean((y - p) ** 2))
    num = float(np.sum((y - p) * (1.0 - 2.0 * p)))
    denom = float(np.sqrt(np.sum(((1.0 - 2.0 * p) ** 2) * p * (1.0 - p))))
    if denom <= 1e-12:
        return {"z_stat": 0.0, "p_value": 1.0, "brier_score": brier}
    z_stat = num / denom
    return {"z_stat": float(z_stat), "p_value": float(2.0 * norm.sf(abs(z_stat))), "brier_score": brier}


def calibration_slope_intercept(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute Cox (1958) logistic calibration slope and intercept."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p / (1.0 - p))
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(logit_p.reshape(-1, 1), y)
    return {"calib_intercept": float(lr.intercept_[0]), "calib_slope": float(lr.coef_[0, 0])}


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across uniform probability bins."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (p >= edges[i]) & (p <= edges[i + 1] if i == n_bins - 1 else p < edges[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / len(y)) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def decile_lift_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Build Gains & Lift table ordered from highest to lowest predicted churn probability."""
    tmp = pd.DataFrame({"y": np.asarray(y_true, dtype=int), "p": np.asarray(y_prob, dtype=float)})
    tmp = tmp.sort_values("p", ascending=False).reset_index(drop=True)
    tmp["decile"] = pd.qcut(tmp.index, q=n_bins, labels=False) + 1
    base_rate = float(tmp["y"].mean())
    total_pos = int(tmp["y"].sum())

    grp = tmp.groupby("decile", as_index=False).agg(
        n_obs=("y", "count"),
        n_churners=("y", "sum"),
        mean_pred_prob=("p", "mean"),
    )
    grp["obs_churn_rate"] = grp["n_churners"] / grp["n_obs"]
    grp["lift"] = grp["obs_churn_rate"] / base_rate
    grp["cum_churners"] = grp["n_churners"].cumsum()
    grp["cum_capture_rate"] = grp["cum_churners"] / max(total_pos, 1)
    grp["cum_obs_pct"] = grp["n_obs"].cumsum() / len(tmp)
    grp["cum_lift"] = grp["cum_capture_rate"] / grp["cum_obs_pct"]
    return grp


def compute_empc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    clv: float = 1000.0,
    incentive_cost: float = 50.0,
    contact_cost: float = 10.0,
    gamma_alpha: float = 6.0,
    gamma_beta: float = 14.0,
) -> Dict[str, object]:
    """Compute Verbraken, Verbeke & Baesens (2013, IEEE TKDE) Expected Maximum Profit (EMPC).

    At threshold t and save probability gamma:
        P(t; gamma) = pi1 * TPR(t) * [gamma * (CLV - d) - f] - pi0 * FPR(t) * (d + f)
    where d = incentive_cost, f = contact_cost, and gamma ~ Beta(gamma_alpha, gamma_beta).
    Note: Verbraken et al. (2013) assume non-churners targeted accept the incentive at cost d + f,
    while saved churners yield net retention benefit (CLV - d) minus contact cost f.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_prob, dtype=float)
    pi1 = float(np.mean(y == 1))
    pi0 = 1.0 - pi1

    # ROC curve operating points sorted by descending score threshold
    fpr, tpr, thresholds = roc_curve(y, s)
    eta = pi0 * fpr + pi1 * tpr  # targeted customer fraction at each threshold

    mean_gamma = gamma_alpha / (gamma_alpha + gamma_beta)
    benefit_pos_mean = mean_gamma * (clv - incentive_cost) - contact_cost
    cost_neg = incentive_cost + contact_cost
    det_profit_curve = pi1 * tpr * benefit_pos_mean - pi0 * fpr * cost_neg
    best_det_idx = int(np.argmax(det_profit_curve))

    # Gauss-Legendre integration over gamma in (0, 1) under Beta(gamma_alpha, gamma_beta)
    nodes, weights = np.polynomial.legendre.leggauss(80)
    gammas = 0.5 * (nodes + 1.0)
    w_grid = 0.5 * weights
    pdf = (
        (gammas ** (gamma_alpha - 1.0))
        * ((1.0 - gammas) ** (gamma_beta - 1.0))
        / beta_fn(gamma_alpha, gamma_beta)
    )
    quad_w = w_grid * pdf

    empc_val = 0.0
    opt_eta = 0.0
    for g_val, w in zip(gammas, quad_w):
        b_pos = g_val * (clv - incentive_cost) - contact_cost
        prof = pi1 * tpr * b_pos - pi0 * fpr * cost_neg
        idx = int(np.argmax(prof))
        empc_val += w * float(prof[idx])
        opt_eta += w * float(eta[idx])

    curve_df = pd.DataFrame(
        {
            "threshold": thresholds,
            "target_fraction": eta,
            "tpr": tpr,
            "fpr": fpr,
            "profit_per_customer_at_mean_gamma": det_profit_curve,
        }
    )

    return {
        "empc_per_customer": float(empc_val),
        "empc_optimal_fraction": float(opt_eta),
        "mpc_at_mean_gamma": float(det_profit_curve[best_det_idx]),
        "mpc_optimal_fraction": float(eta[best_det_idx]),
        "mpc_optimal_threshold": float(thresholds[best_det_idx]),
        "mean_gamma": float(mean_gamma),
        "clv_assumed": float(clv),
        "incentive_cost": float(incentive_cost),
        "contact_cost": float(contact_cost),
        "profit_curve": curve_df,
    }


def compute_individual_retention_ev(
    p_churn: np.ndarray,
    clv_i: np.ndarray,
    gamma: float = 0.30,
    incentive_cost: float = 50.0,
    contact_cost: float = 10.0,
) -> Dict[str, object]:
    """Compute customer-level expected net retention value (Lemmens & Gupta, 2020).

    E[Delta Pi_i] = p_i * gamma * (CLV_i - d) - (1 - p_i) * d - f
    Target customer i if and only if E[Delta Pi_i] > 0.
    """
    p = np.asarray(p_churn, dtype=float)
    clv = np.asarray(clv_i, dtype=float)
    ev = p * gamma * (clv - incentive_cost) - (1.0 - p) * incentive_cost - contact_cost
    target_mask = ev > 0.0
    return {
        "expected_net_value": ev,
        "target_mask": target_mask,
        "n_targeted": int(target_mask.sum()),
        "target_fraction": float(target_mask.mean()),
        "total_expected_net_profit": float(ev[target_mask].sum()),
        "mean_expected_net_profit_per_cust": float(ev[target_mask].sum() / len(p)),
    }


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Compute stratified bootstrap percentile confidence interval."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        s = np.concatenate(
            [
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ]
        )
        vals[b] = metric_fn(y[s], p[s])
    return float(np.quantile(vals, alpha / 2.0)), float(np.quantile(vals, 1.0 - alpha / 2.0))


def evaluate_binary_model(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    clv_empc: float = 1000.0,
    incentive_cost: float = 50.0,
    contact_cost: float = 10.0,
) -> Dict[str, float]:
    """Compute unified discrimination, calibration, top-decile lift, and EMPC metrics."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    auc = float(roc_auc_score(y, p))
    brier = float(brier_score_loss(y, p))
    base_brier = float(np.mean(y) * (1.0 - np.mean(y)))
    cal = calibration_slope_intercept(y, p)
    sp = spiegelhalter_z_test(y, p)
    lift_df = decile_lift_table(y, p, n_bins=10)
    empc_res = compute_empc(
        y, p, clv=clv_empc, incentive_cost=incentive_cost, contact_cost=contact_cost
    )
    return {
        "roc_auc": auc,
        "gini": 2.0 * auc - 1.0,
        "pr_auc": float(average_precision_score(y, p)),
        "ks": ks_statistic(y, p),
        "top_decile_lift": float(lift_df["lift"].iloc[0]),
        "brier": brier,
        "brier_skill": 1.0 - brier / base_brier if base_brier > 0 else 0.0,
        "log_loss": float(log_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "calib_intercept": cal["calib_intercept"],
        "calib_slope": cal["calib_slope"],
        "spiegelhalter_z": sp["z_stat"],
        "spiegelhalter_p": sp["p_value"],
        "empc_per_customer": float(empc_res["empc_per_customer"]),
        "empc_opt_fraction": float(empc_res["empc_optimal_fraction"]),
    }
