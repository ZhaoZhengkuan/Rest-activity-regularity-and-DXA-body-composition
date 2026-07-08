"""
C3 analysis pipeline (public code release).
Figure-generation code has been removed; figures are reproduced separately from the
result CSVs. This module computes RAR metrics, runs survey-weighted models with
Taylor-series linearization, applies Benjamini-Hochberg FDR control, runs sex-stratified
and sensitivity analyses, and writes all result tables.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import shutil
import zipfile

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .dxa import derive_bmd, derive_body_composition
from .io import cycle_file, decode_bytes, normalize_sas_missing, read_xpt
from .rar import compute_hourly_rar_metrics
from .survey import (bh_fdr, weighted_mean, weighted_se, weighted_proportion,
                     survey_ols, svy_ttest_2group, svy_chisq_2group)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
)


@dataclass(frozen=True)
class PipelinePaths:
    project_root: Path
    nhanes_root: Path
    output_root: Path

    @property
    def results(self) -> Path:
        return self.project_root / "results"

    @property
    def figures(self) -> Path:
        return self.project_root / "figures"

    @property
    def manuscript(self) -> Path:
        return self.project_root / "manuscript"


CYCLES = {
    "2011_2012": {"suffix": "G", "cycle_label": "2011-2012"},
    "2013_2014": {"suffix": "H", "cycle_label": "2013-2014"},
}

# ── questionnaire codes that mean refused / don't know ──
_QUESTIONNAIRE_MISSING = {77, 99, 777, 999, 7777, 9999}
# Variables where 7 and 9 are valid responses (NOT missing)
_SMALL_RANGE_VARS = {"SMQ020", "SMQ040", "ALQ101", "PAQ605", "PAQ620",
                     "PAQ650", "PAQ665", "RHQ060", "RHQ074", "MCQ160A",
                     "MCQ160B", "MCQ160F", "MCQ160M", "MCQ160N"}


def _ensure_dirs(paths: PipelinePaths) -> None:
    for p in [paths.results, paths.figures, paths.manuscript, paths.output_root]:
        p.mkdir(parents=True, exist_ok=True)


def _clean_special_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Variable-aware NHANES missing code replacement."""
    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            continue
        if col in _SMALL_RANGE_VARS:
            # For yes/no items (coded 1/2), 7=refused 9=don't know
            out[col] = out[col].replace({7: np.nan, 9: np.nan})
        else:
            for v in _QUESTIONNAIRE_MISSING:
                out[col] = out[col].replace({v: np.nan})
    return out


# ────────────────────────────────────────────────────
# Data loading
# ────────────────────────────────────────────────────

def load_demographics(paths: PipelinePaths) -> pd.DataFrame:
    rows = []
    for cycle, meta in CYCLES.items():
        suffix = meta["suffix"]
        df = read_xpt(
            cycle_file(paths.nhanes_root, cycle, f"DEMO_{suffix}.XPT"),
            ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3", "DMDEDUC2",
             "INDFMPIR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"],
        )
        df["cycle"] = meta["cycle_label"]
        df["WTMEC4YR"] = df["WTMEC2YR"] / 2.0
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def load_bmx(paths: PipelinePaths) -> pd.DataFrame:
    rows = []
    for cycle, meta in CYCLES.items():
        suffix = meta["suffix"]
        df = read_xpt(cycle_file(paths.nhanes_root, cycle, f"BMX_{suffix}.XPT"),
                      ["SEQN", "BMXBMI", "BMXWAIST", "BMXHT", "BMXWT"])
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def _load_optional(paths: PipelinePaths, cycle: str, filename: str, columns: list[str]) -> pd.DataFrame:
    p = cycle_file(paths.nhanes_root, cycle, filename)
    if not p.exists():
        return pd.DataFrame(columns=["SEQN"])
    return read_xpt(p, columns)


def load_covariates(paths: PipelinePaths) -> pd.DataFrame:
    rows = []
    for cycle, meta in CYCLES.items():
        suffix = meta["suffix"]
        seqn = read_xpt(cycle_file(paths.nhanes_root, cycle, f"DEMO_{suffix}.XPT"), ["SEQN"])
        cov = seqn.copy()
        modules = [
            (f"SMQ_{suffix}.XPT", ["SEQN", "SMQ020", "SMQ040"]),
            (f"ALQ_{suffix}.XPT", ["SEQN", "ALQ101", "ALQ130"]),
            (f"DPQ_{suffix}.XPT", ["SEQN"] + [f"DPQ{i:03d}" for i in range(10, 100, 10)]),
            (f"SLQ_{suffix}.XPT", ["SEQN", "SLD010H"]),
            (f"VID_{suffix}.XPT", ["SEQN", "LBXVIDMS"]),
            (f"GHB_{suffix}.XPT", ["SEQN", "LBXGH"]),
            (f"BIOPRO_{suffix}.XPT", ["SEQN", "LBXSCA", "LBXSPH", "LBXSAPSI", "LBXSCR"]),
            (f"MCQ_{suffix}.XPT", ["SEQN", "MCQ160A", "MCQ160B", "MCQ160F", "MCQ160M", "MCQ160N"]),
            (f"PAQ_{suffix}.XPT", ["SEQN", "PAQ605", "PAQ620", "PAQ650", "PAQ665"]),
            (f"RHQ_{suffix}.XPT", ["SEQN", "RHQ060", "RHQ074"]),
            (f"HSCRP_{suffix}.XPT", ["SEQN", "LBXHSCRP"]),
        ]
        for filename, cols in modules:
            cov = cov.merge(_load_optional(paths, cycle, filename, cols), on="SEQN", how="left")
        cov["cycle"] = meta["cycle_label"]
        rows.append(cov)
    cov = pd.concat(rows, ignore_index=True)
    cov = _clean_special_missing(cov)
    dpq_cols = [c for c in cov.columns if c.startswith("DPQ") and c not in ("DPQ100",)]
    cov["phq9"] = cov[dpq_cols].where(cov[dpq_cols].le(3)).sum(axis=1, min_count=1)
    cov["smoking_current"] = np.where(
        cov["SMQ020"].eq(1) & cov["SMQ040"].isin([1, 2]), 1,
        np.where(cov["SMQ020"].notna(), 0, np.nan))
    cov["alcohol_12plus"] = np.where(
        cov["ALQ101"].eq(1), 1,
        np.where(cov["ALQ101"].notna(), 0, np.nan))
    paq_cols = ["PAQ605", "PAQ620", "PAQ650", "PAQ665"]
    cov["self_report_any_activity"] = cov[paq_cols].eq(1).any(axis=1).astype(float)
    cov["diabetes"] = np.where(cov["MCQ160F"].eq(1), 1, np.where(cov["MCQ160F"].notna(), 0, np.nan))
    cov["arthritis"] = np.where(cov["MCQ160A"].eq(1), 1, np.where(cov["MCQ160A"].notna(), 0, np.nan))
    cov["thyroid_condition"] = np.where(cov["MCQ160M"].eq(1), 1, np.where(cov["MCQ160M"].notna(), 0, np.nan))
    cov["postmenopausal_proxy"] = np.where(
        cov["RHQ060"].eq(2) | cov["RHQ074"].eq(1), 1,
        np.where(cov["RHQ060"].notna(), 0, np.nan))
    keep = ["SEQN", "cycle", "smoking_current", "alcohol_12plus", "phq9",
            "SLD010H", "LBXVIDMS", "LBXGH", "LBXSCA", "LBXSPH", "LBXSAPSI",
            "LBXSCR", "LBXHSCRP", "self_report_any_activity", "diabetes",
            "arthritis", "thyroid_condition", "postmenopausal_proxy"]
    return cov[[c for c in keep if c in cov.columns]]


def _parse_time_to_minutes(x: object) -> int:
    if pd.isna(x):
        return 0
    s = str(x).strip()
    parts = s.split(":")
    if len(parts) < 2:
        return 0
    return int(parts[0]) * 60 + int(parts[1])


def _valid_day_table(paths: PipelinePaths, cycle: str, suffix: str) -> pd.DataFrame:
    day = read_xpt(
        cycle_file(paths.nhanes_root, cycle, f"PAXDAY_{suffix}.XPT"),
        ["SEQN", "PAXDAYD", "PAXDAYWD", "PAXSSNDP", "PAXMSTD",
         "PAXWWMD", "PAXSWMD", "PAXNWMD", "PAXUMD", "PAXVMD"],
    )
    day["wear_minutes"] = (pd.to_numeric(day["PAXWWMD"], errors="coerce").fillna(0)
                           + pd.to_numeric(day["PAXSWMD"], errors="coerce").fillna(0))
    day["valid_day"] = day["wear_minutes"].ge(600)
    day["is_weekend"] = day["PAXDAYWD"].astype(str).isin(["1", "7"])
    elig = (day.groupby("SEQN")
            .agg(n_valid_days=("valid_day", "sum"),
                 weekend_valid=("is_weekend", lambda x: bool((x & day.loc[x.index, "valid_day"]).any())))
            .reset_index())
    elig["pax_eligible"] = elig["n_valid_days"].ge(4) & elig["weekend_valid"]
    day = day.merge(elig[["SEQN", "pax_eligible"]], on="SEQN", how="left")
    day = day[day["valid_day"] & day["pax_eligible"]].copy()
    day["day"] = pd.to_numeric(day["PAXDAYD"], errors="coerce").astype(int)
    day["day_start_sample"] = pd.to_numeric(day["PAXSSNDP"], errors="coerce").fillna(0)
    day["start_minute"] = day["PAXMSTD"].map(_parse_time_to_minutes)
    return day[["SEQN", "day", "PAXDAYWD", "day_start_sample", "start_minute", "wear_minutes"]]


def compute_accelerometry(paths: PipelinePaths) -> pd.DataFrame:
    rows = []
    for cycle, meta in CYCLES.items():
        suffix = meta["suffix"]
        valid_days = _valid_day_table(paths, cycle, suffix)
        if valid_days.empty:
            continue
        hr_path = cycle_file(paths.nhanes_root, cycle, f"PAXHR_{suffix}.XPT")
        valid_days["SEQN"] = valid_days["SEQN"].astype(float)
        valid_days["day"] = valid_days["day"].astype(str)
        print(f"Reading hourly accelerometry {cycle}...", flush=True)
        hr = read_xpt(hr_path, ["SEQN", "PAXDAYH", "PAXSSNHP", "PAXMTSH", "PAXWWMH", "PAXSWMH", "PAXQFH"])
        hr["day"] = hr["PAXDAYH"].astype(str)
        hr = hr.merge(valid_days, on=["SEQN", "day"], how="inner")
        if hr.empty:
            continue
        wear_minutes = pd.to_numeric(hr["PAXWWMH"], errors="coerce").fillna(0) + pd.to_numeric(hr["PAXSWMH"], errors="coerce").fillna(0)
        qf = pd.to_numeric(hr["PAXQFH"], errors="coerce").fillna(0)
        mims_sum = pd.to_numeric(hr["PAXMTSH"], errors="coerce")
        hr = hr[wear_minutes.gt(0) & qf.eq(0) & mims_sum.ge(0)].copy()
        wear_minutes = wear_minutes.loc[hr.index]
        offset = ((pd.to_numeric(hr["PAXSSNHP"], errors="coerce").fillna(0) - hr["day_start_sample"]) / 288000.0).round().astype(int)
        hr["hour"] = ((hr["start_minute"] // 60) + offset) % 24
        hr["mims"] = mims_sum.loc[hr.index] / wear_minutes.clip(lower=1)
        hour_df = hr.rename(columns={"SEQN": "seqn"})[["seqn", "day", "hour", "mims"]]
        rar = compute_hourly_rar_metrics(hour_df, subject_col="seqn", day_col="day", hour_col="hour", value_col="mims")
        rar = rar.rename(columns={"seqn": "SEQN"})
        rar["cycle"] = meta["cycle_label"]
        rows.append(rar)
        rar.to_csv(paths.results / f"rar_metrics_{cycle}.csv", index=False)
        print(f"  → {rar.shape[0]} participants", flush=True)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    out.to_csv(paths.results / "rar_metrics.csv", index=False)
    return out


def load_body_composition(paths: PipelinePaths) -> pd.DataFrame:
    rows = []
    for cycle, meta in CYCLES.items():
        suffix = meta["suffix"]
        dxx = read_xpt(cycle_file(paths.nhanes_root, cycle, f"DXX_{suffix}.XPT"))
        ag = read_xpt(cycle_file(paths.nhanes_root, cycle, f"DXXAG_{suffix}.XPT"))
        bmx = read_xpt(cycle_file(paths.nhanes_root, cycle, f"BMX_{suffix}.XPT"),
                       ["SEQN", "BMXHT", "BMXBMI", "BMXWAIST", "BMXWT"])
        df = dxx.merge(ag, on="SEQN", how="left").merge(bmx, on="SEQN", how="left")
        df["cycle"] = meta["cycle_label"]
        rows.append(derive_body_composition(df))
    return pd.concat(rows, ignore_index=True)


def load_bmd(paths: PipelinePaths) -> pd.DataFrame:
    fem = read_xpt(cycle_file(paths.nhanes_root, "2013_2014", "DXXFEM_H.XPT"))
    spn = read_xpt(cycle_file(paths.nhanes_root, "2013_2014", "DXXSPN_H.XPT"))
    df = fem.merge(spn, on="SEQN", how="outer")
    df["cycle"] = "2013-2014"
    return derive_bmd(df)


def build_datasets(paths: PipelinePaths) -> tuple[pd.DataFrame, pd.DataFrame]:
    demo = load_demographics(paths)
    bmx = load_bmx(paths)
    cov = load_covariates(paths)
    rar_path = paths.results / "rar_metrics.csv"
    rar = pd.read_csv(rar_path) if rar_path.exists() else compute_accelerometry(paths)
    body = load_body_composition(paths)
    bmd = load_bmd(paths)

    # ── Exclusion tracking for STROBE flow ──
    flow = []
    n_mec = int(demo.shape[0])
    flow.append(("NHANES 2011-2014 MEC-examined participants (both cycles)", n_mec, ""))

    n_accel = int(rar["SEQN"].nunique())
    flow.append(("With valid wrist accelerometry (>=4 days incl. >=1 weekend, >=600 wear min/day)",
                 n_accel, f"excluded {n_mec - n_accel} without valid accelerometry"))

    base = (demo.merge(bmx, on="SEQN", how="left")
                .merge(cov, on=["SEQN", "cycle"], how="left")
                .merge(rar, on=["SEQN", "cycle"], how="inner"))
    n_base = int(base["SEQN"].nunique())

    # ---- Body-composition branch ----
    body_merged = base.merge(body, on=["SEQN", "cycle"], how="inner")
    for col in ["BMXBMI", "BMXWAIST", "BMXHT", "BMXWT"]:
        for tag in ("_x", "_y"):
            if f"{col}{tag}" in body_merged.columns:
                body_merged[col] = body_merged[f"{col}{tag}"]
                break
    n_body_dxa_merge = int(body_merged["SEQN"].nunique())
    body_age = body_merged[(body_merged["RIDAGEYR"] >= 20) & (body_merged["RIDAGEYR"] <= 59)].copy()
    n_body_age = int(body_age["SEQN"].nunique())
    body_ds = body_age[body_age["valid_whole_body_dxa"]].copy()
    n_body_final = int(body_ds.shape[0])
    body_ds["sex"] = body_ds["RIAGENDR"].map({1: "Male", 2: "Female"})

    flow.append(("Accelerometry x whole-body DXA merged", n_body_dxa_merge, ""))
    flow.append(("Body-composition: restricted to ages 20-59", n_body_age,
                 f"excluded {n_body_dxa_merge - n_body_age} outside age 20-59"))
    flow.append(("Body-composition ANALYTIC SAMPLE (valid whole-body DXA)", n_body_final,
                 f"excluded {n_body_age - n_body_final} without valid whole-body DXA"))

    # complete-covariate count for the primary model (informational, not an exclusion of the sample)
    primary_cov = ["RIDAGEYR", "RIAGENDR", "RIDRETH3", "INDFMPIR", "BMXBMI",
                   "smoking_current", "alcohol_12plus", "self_report_any_activity",
                   "diabetes", "LBXVIDMS", "tac_mean", "is"]
    have_cov = [c for c in primary_cov if c in body_ds.columns]
    n_complete = int(body_ds[have_cov].dropna().shape[0])
    flow.append(("Body-composition with complete primary-model covariates",
                 n_complete, f"{n_body_final - n_complete} dropped by listwise deletion in adjusted models"))

    # ---- BMD branch ----
    bmd_merged = base[base["cycle"].eq("2013-2014")].merge(bmd, on=["SEQN", "cycle"], how="inner")
    n_bmd_merge = int(bmd_merged["SEQN"].nunique())
    bmd_age = bmd_merged[bmd_merged["RIDAGEYR"] >= 40].copy()
    n_bmd_age = int(bmd_age["SEQN"].nunique())
    bmd_ds = bmd_age[bmd_age["valid_femur_dxa"] | bmd_age["valid_spine_dxa"]].copy()
    n_bmd_final = int(bmd_ds.shape[0])
    bmd_ds["sex"] = bmd_ds["RIAGENDR"].map({1: "Male", 2: "Female"})

    flow.append(("BMD branch: 2013-2014 accelerometry x femur/spine DXA merged", n_bmd_merge,
                 "femur/spine DXA not collected in 2011-2012"))
    flow.append(("BMD: restricted to ages >=40", n_bmd_age,
                 f"excluded {n_bmd_merge - n_bmd_age} younger than 40"))
    flow.append(("BMD ANALYTIC SAMPLE (valid femur or spine DXA)", n_bmd_final,
                 f"excluded {n_bmd_age - n_bmd_final} without valid femur/spine DXA"))

    flow_df = pd.DataFrame(flow, columns=["step", "n", "note"])
    flow_df.to_csv(paths.results / "strobe_flow.csv", index=False)

    body_ds.to_csv(paths.results / "analysis_body_composition.csv", index=False)
    bmd_ds.to_csv(paths.results / "analysis_bmd.csv", index=False)
    return body_ds, bmd_ds


# ────────────────────────────────────────────────────
# Modeling
# ────────────────────────────────────────────────────

EXPOSURES = ["iv", "is", "ra", "m10", "l5"]
BODY_OUTCOMES = ["almi", "body_fat_pct", "android_gynoid_ratio"]
BMD_OUTCOMES = ["femur_neck_bmd", "total_hip_bmd", "lumbar_spine_bmd"]
BASE_COV = ["RIDAGEYR", "RIAGENDR", "RIDRETH3", "INDFMPIR"]
# PHQ-9 removed from the primary model: ~37% missingness in NHANES (DPQ subsample)
# caused ~40% listwise sample loss. It is retained only in a sensitivity analysis.
FULL_COV = BASE_COV + ["BMXBMI", "smoking_current", "alcohol_12plus",
                        "self_report_any_activity", "diabetes", "LBXVIDMS"]
TAC_COV = FULL_COV + ["tac_mean"]
# Covariate set including PHQ-9, used only for the depression-adjustment sensitivity analysis
FULL_COV_PHQ = FULL_COV + ["phq9"]
TAC_COV_PHQ = FULL_COV_PHQ + ["tac_mean"]


def _standardize(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        sd = out[col].std(skipna=True)
        mu = out[col].mean(skipna=True)
        out[f"z_{col}"] = (out[col] - mu) / sd if sd and np.isfinite(sd) else np.nan
    return out


def _run_model_set(df, outcomes, exposures, weight, dataset_name, label_suffix=""):
    """Run 4-level model hierarchy for all outcome × exposure pairs."""
    zcols = exposures + outcomes + ["tac_mean"]
    zdf = _standardize(df, zcols)
    rows = []
    for outcome in outcomes:
        for exposure in exposures:
            for model_name, covars in [
                ("model1_crude", []),
                ("model2_demographic", BASE_COV),
                ("model3_full", FULL_COV),
                ("model4_full_plus_tac", TAC_COV),
            ]:
                res = survey_ols(zdf, f"z_{outcome}", f"z_{exposure}", covars, weight)
                res.update({"dataset": dataset_name, "outcome_raw": outcome,
                            "exposure_raw": exposure,
                            "model": model_name + label_suffix})
                rows.append(res)
    return rows


def run_models(paths: PipelinePaths, body: pd.DataFrame, bmd: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # ── Primary models ──
    rows += _run_model_set(body, BODY_OUTCOMES, EXPOSURES, "WTMEC4YR", "body_composition")
    rows += _run_model_set(bmd, BMD_OUTCOMES, EXPOSURES, "WTMEC2YR", "bmd")

    # ── Sex-stratified ──
    for sex_val in ["Male", "Female"]:
        sub = body[body["sex"] == sex_val]
        if sub.shape[0] > 100:
            rows += _run_model_set(sub, BODY_OUTCOMES, EXPOSURES, "WTMEC4YR",
                                   f"body_{sex_val.lower()}", f"_sex_{sex_val.lower()}")
        sub_b = bmd[bmd["sex"] == sex_val]
        if sub_b.shape[0] > 100:
            rows += _run_model_set(sub_b, BMD_OUTCOMES, EXPOSURES, "WTMEC2YR",
                                   f"bmd_{sex_val.lower()}", f"_sex_{sex_val.lower()}")

    # ── Sex interaction (Model 4 only): report the interaction-term estimate ──
    for ds_name, df, outcomes, weight in [
        ("body_composition", body, BODY_OUTCOMES, "WTMEC4YR"),
        ("bmd", bmd, BMD_OUTCOMES, "WTMEC2YR"),
    ]:
        zcols = EXPOSURES + outcomes + ["tac_mean"]
        zdf = _standardize(df, zcols)
        zdf["female"] = (zdf["RIAGENDR"] == 2).astype(float)
        for outcome in outcomes:
            for exposure in EXPOSURES:
                int_var = f"z_{exposure}_x_female"
                zdf[int_var] = zdf[f"z_{exposure}"] * zdf["female"]
                int_covars = TAC_COV + ["female", int_var]
                # report_term=int_var → beta/se/p refer to the interaction term
                res = survey_ols(zdf, f"z_{outcome}", f"z_{exposure}", int_covars,
                                 weight, report_term=int_var)
                res.update({"dataset": ds_name, "outcome_raw": outcome,
                            "exposure_raw": exposure,
                            "model": "model4_interaction_sex"})
                rows.append(res)

    # ── Sensitivity: exclude thyroid disease ──
    body_no_thy = body[body["thyroid_condition"].ne(1) | body["thyroid_condition"].isna()]
    if body_no_thy.shape[0] > 100:
        rows += _run_model_set(body_no_thy, BODY_OUTCOMES, EXPOSURES, "WTMEC4YR",
                               "body_sens_no_thyroid", "_sens_no_thyroid")

    # ── Sensitivity: exclude arthritis ──
    body_no_arth = body[body["arthritis"].ne(1) | body["arthritis"].isna()]
    if body_no_arth.shape[0] > 100:
        rows += _run_model_set(body_no_arth, BODY_OUTCOMES, EXPOSURES, "WTMEC4YR",
                               "body_sens_no_arthritis", "_sens_no_arthritis")

    # ── Sensitivity: BMD ≥50 years ──
    bmd_50 = bmd[bmd["RIDAGEYR"] >= 50]
    if bmd_50.shape[0] > 100:
        rows += _run_model_set(bmd_50, BMD_OUTCOMES, EXPOSURES, "WTMEC2YR",
                               "bmd_sens_age50plus", "_sens_age50")

    # ── Sensitivity: additional adjustment for PHQ-9 depression score ──
    # PHQ-9 is excluded from the primary model because of ~37% missingness;
    # here we add it back (Model 4 + PHQ-9) to confirm the primary IS results
    # are not confounded by depressive symptoms, accepting the sample loss.
    zcols = EXPOSURES + BODY_OUTCOMES + ["tac_mean"]
    zdf_phq = _standardize(body, zcols)
    for outcome in BODY_OUTCOMES:
        for exposure in EXPOSURES:
            res = survey_ols(zdf_phq, f"z_{outcome}", f"z_{exposure}",
                             TAC_COV_PHQ, "WTMEC4YR")
            res.update({"dataset": "body_sens_phq9", "outcome_raw": outcome,
                        "exposure_raw": exposure,
                        "model": "model4_full_plus_tac_sens_phq9"})
            rows.append(res)

    # ── Sensitivity: waist instead of BMI ──
    waist_cov = [c if c != "BMXBMI" else "BMXWAIST" for c in FULL_COV]
    waist_tac_cov = waist_cov + ["tac_mean"]
    zcols = EXPOSURES + BODY_OUTCOMES + ["tac_mean"]
    zdf = _standardize(body, zcols)
    for outcome in BODY_OUTCOMES:
        for exposure in EXPOSURES:
            res = survey_ols(zdf, f"z_{outcome}", f"z_{exposure}", waist_tac_cov, "WTMEC4YR")
            res.update({"dataset": "body_sens_waist", "outcome_raw": outcome,
                        "exposure_raw": exposure, "model": "model4_full_plus_tac_sens_waist"})
            rows.append(res)

    results = pd.DataFrame(rows)
    # FDR on primary Model 4 only
    results["q"] = np.nan
    mask = results["model"].eq("model4_full_plus_tac")
    if mask.any():
        # Separate FDR for body and BMD
        for ds in ["body_composition", "bmd"]:
            ds_mask = mask & results["dataset"].eq(ds)
            if ds_mask.any():
                results.loc[ds_mask, "q"] = bh_fdr(results.loc[ds_mask, "p"].to_numpy())
    results.to_csv(paths.results / "model_results.csv", index=False)
    print(f"Models complete: {results.shape[0]} rows", flush=True)

    # ── Original-unit effect sizes for interpretable reporting ──
    # Re-fit Model 4 with a standardized exposure but an UNSTANDARDIZED outcome,
    # so the coefficient = change in the outcome's natural units per 1-SD of the RAR metric.
    unit_rows = []
    unit_map = {
        "almi": "kg/m2", "body_fat_pct": "percentage points",
        "android_gynoid_ratio": "ratio units",
        "femur_neck_bmd": "g/cm2", "total_hip_bmd": "g/cm2", "lumbar_spine_bmd": "g/cm2",
    }
    for dataset_name, df, outcomes, weight in [
        ("body_composition", body, BODY_OUTCOMES, "WTMEC4YR"),
        ("bmd", bmd, BMD_OUTCOMES, "WTMEC2YR"),
    ]:
        zdf = _standardize(df, EXPOSURES + ["tac_mean"])  # standardize exposures only
        for outcome in outcomes:
            for exposure in EXPOSURES:
                res = survey_ols(zdf, outcome, f"z_{exposure}", TAC_COV, weight)
                res.update({"dataset": dataset_name, "outcome_raw": outcome,
                            "exposure_raw": exposure, "unit": unit_map.get(outcome, ""),
                            "interpretation": f"change in {outcome} ({unit_map.get(outcome,'')}) per +1 SD {exposure.upper()}"})
                unit_rows.append(res)
    unit_df = pd.DataFrame(unit_rows)
    unit_df.to_csv(paths.results / "effect_sizes_original_units.csv", index=False)

    return results


# ────────────────────────────────────────────────────
# Descriptive outputs
# ────────────────────────────────────────────────────

def write_descriptive_outputs(paths: PipelinePaths, body: pd.DataFrame, bmd: pd.DataFrame) -> None:
    # Sample flow: prefer the detailed STROBE flow written by build_datasets
    strobe_path = paths.results / "strobe_flow.csv"
    if strobe_path.exists():
        flow_df = pd.read_csv(strobe_path)
        flow_df.to_csv(paths.results / "sample_flow.csv", index=False)
    else:
        flow_rows = [
            {"step": "Body composition analytic sample (ages 20-59, valid whole-body DXA)",
             "n": int(body.shape[0]), "note": "primary"},
            {"step": "BMD analytic sample (ages >=40, 2013-2014, valid femur/spine DXA)",
             "n": int(bmd.shape[0]), "note": "secondary"},
        ]
        pd.DataFrame(flow_rows).to_csv(paths.results / "sample_flow.csv", index=False)

    # Table 1: wide format with a male-vs-female design-based P value
    wt = "WTMEC4YR"
    st = "SDMVSTRA"
    cl = "SDMVPSU"
    continuous_vars = ["RIDAGEYR", "BMXBMI", "BMXWAIST", "iv", "is", "ra", "m10", "l5",
                       "tac_mean", "almi", "body_fat_pct", "android_gynoid_ratio",
                       "LBXVIDMS", "LBXGH", "LBXHSCRP", "phq9"]
    binary_vars = ["smoking_current", "alcohol_12plus", "diabetes", "arthritis", "thyroid_condition"]
    male = body[body["sex"] == "Male"]
    female = body[body["sex"] == "Female"]

    def _cont_cell(sub, var):
        return f"{weighted_mean(sub[var], sub[wt]):.2f} ({weighted_se(sub[var], sub[wt], sub[st], sub[cl]):.2f})"

    def _bin_cell(sub, var):
        return f"{100*weighted_proportion(sub[var], sub[wt]):.1f}%"

    t1_rows = []
    for var in continuous_vars:
        if var not in body.columns:
            continue
        p = svy_ttest_2group(body[var], body[wt], body["sex"], body[st], body[cl])
        t1_rows.append({
            "variable": var, "type": "continuous, weighted mean (SE)",
            "overall": _cont_cell(body, var),
            "male": _cont_cell(male, var),
            "female": _cont_cell(female, var),
            "p_male_vs_female": f"{p:.3g}" if np.isfinite(p) else "",
            "n": int(body[var].notna().sum()),
        })
    for var in binary_vars:
        if var not in body.columns:
            continue
        p = svy_chisq_2group(body[var], body[wt], body["sex"], body[st], body[cl])
        t1_rows.append({
            "variable": var, "type": "proportion, weighted %",
            "overall": _bin_cell(body, var),
            "male": _bin_cell(male, var),
            "female": _bin_cell(female, var),
            "p_male_vs_female": f"{p:.3g}" if np.isfinite(p) else "",
            "n": int(body[var].notna().sum()),
        })
    if "RIDRETH3" in body.columns:
        race_map = {1: "Mexican American", 2: "Other Hispanic", 3: "NH White",
                    4: "NH Black", 6: "NH Asian", 7: "Other/Multi"}
        for code, label in race_map.items():
            ind = (body["RIDRETH3"] == code).astype(float)
            ind_m = (male["RIDRETH3"] == code).astype(float)
            ind_f = (female["RIDRETH3"] == code).astype(float)
            p = svy_chisq_2group(ind, body[wt], body["sex"], body[st], body[cl])
            t1_rows.append({
                "variable": f"race_{label}", "type": "proportion, weighted %",
                "overall": f"{100*weighted_proportion(ind, body[wt]):.1f}%",
                "male": f"{100*weighted_proportion(ind_m, male[wt]):.1f}%",
                "female": f"{100*weighted_proportion(ind_f, female[wt]):.1f}%",
                "p_male_vs_female": f"{p:.3g}" if np.isfinite(p) else "",
                "n": int((body["RIDRETH3"] == code).sum()),
            })
    pd.DataFrame(t1_rows).to_csv(paths.results / "table1_weighted_summary.csv", index=False)


# ────────────────────────────────────────────────────
# Figures
# ────────────────────────────────────────────────────

def make_figures(paths, body, results):
    """Figure generation is excluded from the public code release.
    Figures are reproduced separately from the result CSVs. This is a no-op."""
    return None

def _compute_rcs_predictions(paths: PipelinePaths, body: pd.DataFrame) -> pd.DataFrame | None:
    covars = list(TAC_COV)
    exposure = "is"
    outcomes = BODY_OUTCOMES
    zdf = _standardize(body, [exposure, "tac_mean"] + outcomes)
    preds = []
    for ax, outcome in zip(axes, outcomes):
        cols = [f"z_{outcome}", f"z_{exposure}"] + covars + ["WTMEC4YR"]
        data = zdf[[c for c in cols if c in zdf.columns]].replace([np.inf, -np.inf], np.nan).dropna()
        if data.shape[0] < 200:
            continue
        available_covars = [c for c in covars if c in data.columns]
        formula = f"z_{outcome} ~ cr(z_{exposure}, df=4) + " + " + ".join(available_covars)
        fit = smf.wls(formula, data=data, weights=data["WTMEC4YR"]).fit()
        grid = pd.DataFrame({f"z_{exposure}": np.linspace(
            data[f"z_{exposure}"].quantile(0.02), data[f"z_{exposure}"].quantile(0.98), 120)})
        for cov in available_covars:
            grid[cov] = data[cov].median()
        pred = fit.get_prediction(grid).summary_frame(alpha=0.05)
        plot_df = pd.DataFrame({
            "outcome": outcome, "z_is": grid[f"z_{exposure}"],
            "pred": pred["mean"], "lower": pred["mean_ci_lower"], "upper": pred["mean_ci_upper"],
        })
        preds.append(plot_df)
        ax.plot(plot_df["z_is"], plot_df["pred"], color="#3b6c8e", lw=1.2)
        ax.fill_between(plot_df["z_is"].to_numpy(), plot_df["lower"].to_numpy(),
                        plot_df["upper"].to_numpy(), color="#7aa6c2", alpha=0.25, lw=0)
        ax.set_title(outcome, fontsize=7)
    return pd.concat(preds, ignore_index=True) if preds else None


# ────────────────────────────────────────────────────
# Manuscript
# ────────────────────────────────────────────────────



def package_outputs(paths: PipelinePaths) -> Path:
    for sub in ["results", "figures", "src", "scripts", "tests", "docs"]:
        src = paths.project_root / sub
        dst = paths.output_root / sub
        if dst.exists():
            shutil.rmtree(dst)
        if src.exists():
            shutil.copytree(src, dst)
    for f in ["pyproject.toml"]:
        fp = paths.project_root / f
        if fp.exists():
            shutil.copy2(fp, paths.output_root / f)
    readme = "# C3 NHANES RAR-DXA v3-final\n\nRun: `python scripts/run_c3_pipeline.py`\n"
    (paths.output_root / "README.md").write_text(readme, encoding="utf-8")
    zip_path = paths.output_root.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in paths.output_root.rglob("*"):
            zf.write(path, path.relative_to(paths.output_root.parent))
    return zip_path


def run_pipeline(paths: PipelinePaths) -> dict:
    _ensure_dirs(paths)
    body, bmd = build_datasets(paths)
    write_descriptive_outputs(paths, body, bmd)
    results = run_models(paths, body, bmd)
    # make_figures(...) removed in public code release (figures generated separately)
    # manuscript/cover-letter generation removed from public code release
    zip_path = package_outputs(paths)
    manifest = {
        "body_n": int(body.shape[0]),
        "bmd_n": int(bmd.shape[0]),
        "model_rows": int(results.shape[0]),
        "model_results": str(paths.results / "model_results.csv"),
        "package_zip": str(zip_path),
    }
    (paths.results / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
