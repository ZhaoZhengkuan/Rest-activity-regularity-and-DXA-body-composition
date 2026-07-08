"""NHANES XPT file reading with correct missing-value handling."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


# SAS transport files encode special missing values as this sentinel.
SAS_NUMERIC_MISSING = 5.397605346934028e-79


def decode_bytes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(
                lambda x: x.decode("utf-8", "ignore").strip()
                if isinstance(x, bytes) else x
            )
    return out


def normalize_sas_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Replace SAS transport sentinel values with NaN (not 0.0)."""
    out = df.copy()
    numeric = out.select_dtypes(include=[np.number]).columns
    for col in numeric:
        out.loc[np.isclose(out[col], SAS_NUMERIC_MISSING), col] = np.nan
    return out


def read_xpt(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_sas(path, format="xport")
    df = decode_bytes(df)
    df = normalize_sas_missing(df)
    if columns is not None:
        keep = [c for c in columns if c in df.columns]
        df = df[keep]
    return df


def cycle_file(nhanes_root: str | Path, cycle: str, filename: str) -> Path:
    return Path(nhanes_root) / "raw" / cycle / filename
