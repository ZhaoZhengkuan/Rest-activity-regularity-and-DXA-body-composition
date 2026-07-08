from __future__ import annotations

import numpy as np
import pandas as pd


def _rolling_circular_mean(values: np.ndarray, window: int) -> float:
    if values.size == 0:
        return np.nan
    extended = np.concatenate([values, values[: window - 1]])
    kernel = np.ones(window, dtype=float) / window
    means = np.convolve(extended, kernel, mode="valid")[: values.size]
    return float(np.nanmax(means))


def _rolling_circular_min(values: np.ndarray, window: int) -> float:
    if values.size == 0:
        return np.nan
    extended = np.concatenate([values, values[: window - 1]])
    kernel = np.ones(window, dtype=float) / window
    means = np.convolve(extended, kernel, mode="valid")[: values.size]
    return float(np.nanmin(means))


def _subject_metrics(g: pd.DataFrame, value_col: str, day_col: str, minute_col: str) -> dict[str, float]:
    complete = g[[day_col, minute_col, value_col]].dropna().copy()
    complete[value_col] = complete[value_col].clip(lower=0)

    n_days = int(complete[day_col].nunique())
    tac_mean = float(complete[value_col].mean()) if len(complete) else np.nan

    if len(complete) < 2:
        return {
            "n_valid_days": n_days,
            "tac_mean": tac_mean,
            "iv": np.nan,
            "is": np.nan,
            "ra": np.nan,
            "m10": np.nan,
            "l5": np.nan,
        }

    hourly = (
        complete.assign(hour=(complete[minute_col].astype(int) // 60).clip(0, 23))
        .groupby([day_col, "hour"], observed=True)[value_col]
        .mean()
        .reset_index()
    )
    hourly_values = hourly[value_col].to_numpy(dtype=float)
    denom = np.nansum((hourly_values - np.nanmean(hourly_values)) ** 2)
    iv = float(np.nansum(np.diff(hourly_values) ** 2) / denom) if denom > 0 else 0.0

    by_hour = hourly.groupby("hour", observed=True)[value_col].mean()
    overall_mean = np.nanmean(hourly_values)
    # Canonical IS uses N/p (total obs / bins-per-cycle), not raw day count,
    # to stay in [0, 1] with incomplete days. Here the bins are the hours present.
    n_obs = len(hourly_values)
    p_bins = 24
    is_num = (n_obs / p_bins) * np.nansum((by_hour.to_numpy(dtype=float) - overall_mean) ** 2)
    is_den = np.nansum((hourly_values - overall_mean) ** 2)
    is_ = float(is_num / is_den) if is_den > 0 else 0.0
    is_ = min(is_, 1.0)

    minute_profile = complete.groupby(minute_col, observed=True)[value_col].mean()
    full_profile = minute_profile.reindex(range(1440)).interpolate(limit_direction="both").fillna(tac_mean)
    values = full_profile.to_numpy(dtype=float)
    m10 = _rolling_circular_mean(values, 600)
    l5 = _rolling_circular_min(values, 300)
    ra = float((m10 - l5) / (m10 + l5)) if np.isfinite(m10 + l5) and (m10 + l5) != 0 else np.nan

    return {
        "n_valid_days": n_days,
        "tac_mean": tac_mean,
        "iv": iv,
        "is": is_,
        "ra": ra,
        "m10": m10,
        "l5": l5,
    }


def compute_rar_metrics(
    minutes: pd.DataFrame,
    value_col: str = "mims",
    subject_col: str = "seqn",
    day_col: str = "day",
    minute_col: str = "minute",
) -> pd.DataFrame:
    """Compute nonparametric rest-activity rhythm metrics from minute MIMS data."""
    rows: list[dict[str, float]] = []
    for subject, g in minutes.groupby(subject_col, observed=True, sort=True):
        metrics = _subject_metrics(g, value_col, day_col, minute_col)
        metrics[subject_col] = subject
        rows.append(metrics)
    cols = [subject_col, "n_valid_days", "tac_mean", "iv", "is", "ra", "m10", "l5"]
    return pd.DataFrame(rows)[cols]


def _hourly_subject_metrics(g: pd.DataFrame, value_col: str, day_col: str, hour_col: str) -> dict[str, float]:
    complete = g[[day_col, hour_col, value_col]].dropna().copy()
    complete[value_col] = complete[value_col].clip(lower=0)
    n_days = int(complete[day_col].nunique())
    tac_mean = float(complete[value_col].mean()) if len(complete) else np.nan
    if len(complete) < 2:
        return {"n_valid_days": n_days, "tac_mean": tac_mean, "iv": np.nan, "is": np.nan, "ra": np.nan, "m10": np.nan, "l5": np.nan}

    hourly_values = complete.sort_values([day_col, hour_col])[value_col].to_numpy(dtype=float)
    denom = np.nansum((hourly_values - np.nanmean(hourly_values)) ** 2)
    iv = float(np.nansum(np.diff(hourly_values) ** 2) / denom) if denom > 0 else 0.0

    by_hour = complete.groupby(hour_col, observed=True)[value_col].mean().reindex(range(24)).interpolate(limit_direction="both").fillna(tac_mean)
    profile = by_hour.to_numpy(dtype=float)
    overall_mean = np.nanmean(hourly_values)
    # Canonical van Someren (1999) IS = [N * Σ_h(x̄_h − x̄)²] / [p * Σ_i(x_i − x̄)²]
    # where N = total number of valid observations, p = number of bins per cycle (24).
    # Using N/p (not n_days) keeps IS in [0, 1] even when days have incomplete
    # hourly wear; using raw day count overcounts and can push IS above 1.
    n_obs = len(hourly_values)
    p_bins = 24
    is_num = (n_obs / p_bins) * np.nansum((profile - overall_mean) ** 2)
    is_den = np.nansum((hourly_values - overall_mean) ** 2)
    is_ = float(is_num / is_den) if is_den > 0 else 0.0
    is_ = min(is_, 1.0)  # numerical guard against rounding above the theoretical max

    m10 = _rolling_circular_mean(profile, 10)
    l5 = _rolling_circular_min(profile, 5)
    ra = float((m10 - l5) / (m10 + l5)) if np.isfinite(m10 + l5) and (m10 + l5) != 0 else np.nan
    return {"n_valid_days": n_days, "tac_mean": tac_mean, "iv": iv, "is": is_, "ra": ra, "m10": m10, "l5": l5}


def compute_hourly_rar_metrics(
    hours: pd.DataFrame,
    value_col: str = "mims",
    subject_col: str = "seqn",
    day_col: str = "day",
    hour_col: str = "hour",
) -> pd.DataFrame:
    """Compute nonparametric RAR metrics from released hourly MIMS summaries."""
    rows: list[dict[str, float]] = []
    for subject, g in hours.groupby(subject_col, observed=True, sort=True):
        metrics = _hourly_subject_metrics(g, value_col, day_col, hour_col)
        metrics[subject_col] = subject
        rows.append(metrics)
    cols = [subject_col, "n_valid_days", "tac_mean", "iv", "is", "ra", "m10", "l5"]
    return pd.DataFrame(rows)[cols]
