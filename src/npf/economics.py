"""Segment unit economics and vintage curves, computed in DuckDB SQL and
cross-checked against a pandas implementation."""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"


def connect(loans: pd.DataFrame, panel: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    l = loans.reset_index().rename(columns={"index": "loan_idx"})
    con.register("loans_df", l)
    con.register("panel_df", panel)
    con.execute("CREATE TABLE loans AS SELECT * FROM loans_df")
    con.execute("CREATE TABLE loan_months AS SELECT * FROM panel_df")
    return con


def unit_economics(con, segment: str, cof: float, adv: float, serv: float) -> pd.DataFrame:
    q = (SQL_DIR / "unit_economics.sql").read_text().format(
        cof=cof, adv=adv, serv=serv, segment=segment)
    return con.execute(q).df()


def vintage_curves(con) -> pd.DataFrame:
    return con.execute((SQL_DIR / "vintage_curves.sql").read_text()).df()


def unit_economics_pandas(loans: pd.DataFrame, panel: pd.DataFrame, col: str,
                          cof: float, adv: float, serv: float) -> pd.DataFrame:
    by = panel.groupby("loan_idx")["bal_start"].sum() / 12
    l = loans.assign(balance_years=by.reindex(loans.index).to_numpy())
    l["ncf"] = (l["total_rec_int"] + l["total_rec_late_fee"] - l["principal_loss"] + l["net_recovery"]
                - (cof * adv + serv) * l["balance_years"])
    g = l.groupby(col)
    return pd.DataFrame({
        "ncf_per_dollar": g["ncf"].sum() / g["funded_amnt"].sum(),
        "ncf_return_on_avg_balance": g["ncf"].sum() / g["balance_years"].sum(),
    })


def check_match(sql_df: pd.DataFrame, pd_df: pd.DataFrame) -> float:
    s = sql_df.set_index("segment")[["ncf_per_dollar", "ncf_return_on_avg_balance"]]
    p = pd_df.reindex(s.index)
    return float(np.nanmax(np.abs(s.to_numpy() - p.to_numpy())))
