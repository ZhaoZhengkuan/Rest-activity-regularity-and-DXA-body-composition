"""Survey-weighted estimation with NHANES Taylor-series linearization.

Replaces the original WLS+HC3 approach with proper stratified-clustered
sandwich variance using SDMVSTRA (stratum) and SDMVPSU (cluster).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _clean_xyw(x, w):
    x_arr = np.asarray(x, dtype=float)
    w_arr = np.asarray(w, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(w_arr) & (w_arr > 0)
    return x_arr[mask], w_arr[mask]


def weighted_mean(x, w) -> float:
    x_arr, w_arr = _clean_xyw(x, w)
    return float(np.average(x_arr, weights=w_arr)) if x_arr.size else np.nan


def weighted_se(x, w, stratum, cluster) -> float:
    """Taylor-linearization SE for a weighted mean."""
    df = pd.DataFrame({"x": x, "w": w, "str": stratum, "cl": cluster}).dropna()
    df = df[df["w"] > 0].copy()
    if df.empty:
        return np.nan
    mu = np.average(df["x"], weights=df["w"])
    df["score"] = df["w"] * (df["x"] - mu)
    var = 0.0
    for _, sg in df.groupby("str"):
        clusters = [g["score"].sum() for _, g in sg.groupby("cl")]
        n_h = len(clusters)
        if n_h < 2:
            continue
        c_arr = np.array(clusters)
        c_bar = c_arr.mean()
        var += (n_h / (n_h - 1.0)) * np.sum((c_arr - c_bar) ** 2)
    w_sum = df["w"].sum()
    return float(np.sqrt(var) / w_sum) if w_sum > 0 else np.nan


def weighted_proportion(x, w) -> float:
    x_arr, w_arr = _clean_xyw(x, w)
    if x_arr.size == 0:
        return np.nan
    return float(np.average(x_arr, weights=w_arr))


def svy_ttest_2group(x, w, group, stratum, cluster) -> float:
    """Design-based (Wald) test for a difference in weighted means between two groups.

    Fits a survey-weighted linear model of x on a binary group indicator and
    returns the P value for the group coefficient. Returns NaN if either group
    is empty or the design is degenerate.
    """
    df = pd.DataFrame({"x": x, "w": w, "g": group, "str": stratum, "cl": cluster})
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[df["w"] > 0]
    groups = sorted(df["g"].dropna().unique())
    if len(groups) != 2 or df.empty:
        return np.nan
    df["g01"] = (df["g"] == groups[1]).astype(float)
    res = survey_ols(df, "x", "g01", [], "w", stratum="str", cluster="cl")
    return res.get("p", np.nan)


def svy_chisq_2group(binary_x, w, group, stratum, cluster) -> float:
    """Design-based test for association between a binary variable and a two-level group.

    Implemented as a survey-weighted linear model of the binary variable on the
    group indicator (a linear-probability Wald test), which is design-consistent
    for the difference in weighted proportions. Returns the group P value.
    """
    return svy_ttest_2group(binary_x, w, group, stratum, cluster)


def bh_fdr(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    q = np.full_like(p, np.nan, dtype=float)
    valid = np.isfinite(p)
    pv = p[valid]
    m = pv.size
    if m == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order]
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    q[valid] = out
    return q


def _taylor_variance(X: np.ndarray, residuals: np.ndarray, weights: np.ndarray,
                      strata: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Compute Taylor-series linearization covariance for WLS coefficients.

    This implements the stratified-clustered sandwich estimator used by
    SAS PROC SURVEYREG and R survey::svyglm for NHANES data.
    """
    n, p = X.shape
    Xw = X * weights[:, None]
    A_inv = np.linalg.pinv(Xw.T @ X)
    # score contributions per observation
    scores = X * (residuals * weights)[:, None]  # (n, p)

    B = np.zeros((p, p))
    unique_strata = np.unique(strata[np.isfinite(strata)])
    for h in unique_strata:
        mask_h = strata == h
        cl_ids = np.unique(clusters[mask_h])
        n_h = len(cl_ids)
        if n_h < 2:
            continue
        # cluster totals
        cl_totals = np.zeros((n_h, p))
        for j, cl in enumerate(cl_ids):
            mask_cl = mask_h & (clusters == cl)
            cl_totals[j] = scores[mask_cl].sum(axis=0)
        cl_bar = cl_totals.mean(axis=0)
        diffs = cl_totals - cl_bar
        B += (n_h / (n_h - 1.0)) * (diffs.T @ diffs)

    return A_inv @ B @ A_inv


def survey_ols(df: pd.DataFrame, outcome: str, exposure: str,
               covariates: list[str], weight: str,
               stratum: str = "SDMVSTRA", cluster: str = "SDMVPSU",
               report_term: str | None = None) -> dict:
    """Survey-weighted OLS with Taylor-linearization SEs.

    Uses NHANES stratification (SDMVSTRA) and clustering (SDMVPSU)
    for correct variance estimation.

    If report_term names a covariate, the returned beta/se/p refer to that
    term (used to report interaction-term estimates); otherwise they refer
    to the exposure.
    """
    cols = [outcome, exposure, weight, stratum, cluster] + list(covariates)
    data = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    data = data[data[weight] > 0].copy()
    min_n = max(3, len(covariates) + 2)
    if data.shape[0] < min_n:
        return {"outcome": outcome, "exposure": exposure,
                "beta": np.nan, "se": np.nan, "p": np.nan,
                "n": int(data.shape[0])}

    x_cols = [exposure] + list(covariates)
    X = sm.add_constant(data[x_cols].astype(float).values, has_constant="add")
    y = data[outcome].astype(float).values
    w = data[weight].astype(float).values
    strata_arr = data[stratum].astype(float).values
    cluster_arr = data[cluster].astype(float).values

    # Weighted least squares point estimates
    Xw = X * w[:, None]
    beta = np.linalg.lstsq(Xw.T @ X, Xw.T @ y, rcond=None)[0]
    residuals = y - X @ beta

    # Taylor-linearization variance
    vcov = _taylor_variance(X, residuals, w, strata_arr, cluster_arr)

    # Determine which column to report.
    # X columns: [const, exposure, *covariates].
    if report_term is not None and report_term in x_cols:
        idx = 1 + x_cols.index(report_term)  # +1 for the constant
    else:
        idx = 1  # exposure index in X matrix
    se = float(np.sqrt(vcov[idx, idx])) if vcov[idx, idx] > 0 else np.nan
    beta_exp = float(beta[idx])
    # degrees of freedom: number of masked variance PSU-within-stratum
    # combinations minus number of strata. NHANES SDMVPSU values are reused
    # across strata, so counting global unique PSU codes would collapse the
    # design to only two clusters.
    design_df = pd.DataFrame({"stratum": strata_arr, "cluster": cluster_arr}).dropna()
    n_clusters = design_df.drop_duplicates(["stratum", "cluster"]).shape[0]
    n_strata = design_df["stratum"].nunique()
    dof = max(1, n_clusters - n_strata)
    from scipy import stats as sp_stats
    t_stat = beta_exp / se if se > 0 else np.nan
    p_val = float(2 * sp_stats.t.sf(abs(t_stat), df=dof)) if np.isfinite(t_stat) else np.nan

    return {
        "outcome": outcome,
        "exposure": exposure,
        "beta": beta_exp,
        "se": se,
        "p": p_val,
        "n": int(data.shape[0]),
        "dof": dof,
    }


# Keep the old function name as an alias for backward compatibility
def weighted_ols(df, outcome, exposure, covariates, weight,
                 stratum="SDMVSTRA", cluster="SDMVPSU"):
    return survey_ols(df, outcome, exposure, covariates, weight, stratum, cluster)
