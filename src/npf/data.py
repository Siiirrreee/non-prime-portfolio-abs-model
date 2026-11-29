"""Load and clean the Lending Club 2007-2011 loan file.

The public file has one row per loan with its final outcome (Fully Paid or
Charged Off), issue date, last payment date and lifetime cash flows. There is no
month-by-month payment history, so the monthly panel is reconstructed in
``panel.py`` from those dates.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

RAW_URL = "https://raw.githubusercontent.com/msaricaumbc/DS_data/master/LoanStats3a.csv"
RAW_SHA256 = "7e915d743b0f640b27774adb63ee4db7b82d79f1197e1db36eb94772dc6bd493"
NON_PRIME_GRADES = ["C", "D", "E", "F", "G"]

KEEP = [
    "id", "funded_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
    "purpose", "addr_state", "annual_inc", "dti", "issue_d", "loan_status",
    "total_pymnt", "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "recoveries", "collection_recovery_fee", "last_pymnt_d",
]


def month_index(s: pd.Series) -> pd.Series:
    """'Dec-2011' -> integer months since year 0 (year*12 + month-1)."""
    d = pd.to_datetime(s, format="%b-%Y", errors="coerce")
    return (d.dt.year * 12 + d.dt.month - 1).astype("Int64")


def index_to_period(i: int) -> str:
    return f"{i // 12}-{i % 12 + 1:02d}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=1, low_memory=False, usecols=KEEP)
    return df[df["funded_amnt"].notna()].copy()


def clean(df: pd.DataFrame, grades: list[str] | None = NON_PRIME_GRADES) -> pd.DataFrame:
    """Keep standard-policy loans with a final outcome; parse types."""
    df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
    if grades is not None:
        df = df[df["grade"].isin(grades)]
    df["term"] = df["term"].str.extract(r"(\d+)").astype(int)
    df["int_rate"] = df["int_rate"].astype(str).str.rstrip("%").astype(float) / 100
    df["issue_m"] = month_index(df["issue_d"])
    df["last_m"] = month_index(df["last_pymnt_d"])
    df["charged_off"] = (df["loan_status"] == "Charged Off").astype(int)
    df["net_recovery"] = (df["recoveries"] - df["collection_recovery_fee"]).clip(lower=0)
    df["principal_loss"] = np.where(
        df["charged_off"] == 1, (df["funded_amnt"] - df["total_rec_prncp"]).clip(lower=0), 0.0
    )
    df = df[df["issue_m"].notna()].copy()
    df["issue_m"] = df["issue_m"].astype(int)
    return df.reset_index(drop=True)
