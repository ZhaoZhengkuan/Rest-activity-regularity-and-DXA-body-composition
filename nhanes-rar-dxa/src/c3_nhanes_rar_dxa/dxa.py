from __future__ import annotations

import numpy as np
import pandas as pd


def _mg_to_kg(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce") / 1000.0


def derive_body_composition(df: pd.DataFrame) -> pd.DataFrame:
    """Derive body-composition outcomes from NHANES whole-body and AG DXA fields."""
    out = df.copy()
    limb_cols = ["DXDLALE", "DXDRALE", "DXDLLLE", "DXDRLLE"]
    for col in limb_cols + ["DXDSTFAT", "DXDSTLE", "DXDSTBMC", "BMXHT"]:
        if col not in out:
            out[col] = np.nan

    out["alm_kg"] = sum(_mg_to_kg(out[col]) for col in limb_cols)
    height_m = pd.to_numeric(out["BMXHT"], errors="coerce") / 100.0
    out["almi"] = out["alm_kg"] / (height_m**2)
    out["subtotal_fat_kg"] = _mg_to_kg(out["DXDSTFAT"])
    out["subtotal_lean_kg"] = _mg_to_kg(out["DXDSTLE"])
    out["subtotal_bmc_kg"] = _mg_to_kg(out["DXDSTBMC"])
    out["subtotal_mass_kg"] = out["subtotal_fat_kg"] + out["subtotal_lean_kg"] + out["subtotal_bmc_kg"]
    out["body_fat_pct"] = np.where(
        out["subtotal_mass_kg"] > 0,
        100.0 * out["subtotal_fat_kg"] / out["subtotal_mass_kg"],
        np.nan,
    )
    out["android_gynoid_ratio"] = pd.to_numeric(out.get("DXXAGRAT", np.nan), errors="coerce")
    out["valid_whole_body_dxa"] = pd.to_numeric(out.get("DXAEXSTS", np.nan), errors="coerce").eq(1)
    out["valid_android_gynoid_dxa"] = pd.to_numeric(out.get("DXXAGST", np.nan), errors="coerce").eq(1)
    return out


def derive_bmd(df: pd.DataFrame) -> pd.DataFrame:
    """Map NHANES 2013-2014 femur and spine BMD fields to analysis names."""
    out = df.copy()
    mapping = {
        "DXXNKBMD": "femur_neck_bmd",
        "DXXOFBMD": "total_hip_bmd",
        "DXXTRBMD": "trochanter_bmd",
        "DXXOSBMD": "lumbar_spine_bmd",
    }
    for source, target in mapping.items():
        out[target] = pd.to_numeric(out[source], errors="coerce") if source in out else np.nan
    out["valid_femur_dxa"] = pd.to_numeric(out.get("DXAFMRST", np.nan), errors="coerce").eq(1)
    out["valid_spine_dxa"] = pd.to_numeric(out.get("DXASPNST", np.nan), errors="coerce").eq(1)
    return out
