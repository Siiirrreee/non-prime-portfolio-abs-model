"""Warehouse facility: borrowing base, amortization and covenant tests.

Terms are illustrative, not taken from a real deal:
* eligible receivables = Current + 1-30 DPD
* concentration caps on grades F-G and on 60-month loans
* 85% advance rate; advances amortise down with the borrowing base
* delinquency and net loss triggers sit about 30% above the base-case peak (the
  way lenders usually size them); excess spread must stay positive.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


@dataclass
class FacilityTerms:
    advance_rate: float = 0.85
    cap_fg: float = 0.15           # max share of eligible balance in grades F-G
    cap_60m: float = 0.60          # max share in 60-month loans
    cost_of_funds: float = 0.065   # all-in annual (benchmark + spread), assumption
    servicing_fee: float = 0.015   # annual, on pool balance
    trig_dq60: float = 0.020       # 3-mo avg 60+ DPD / pool balance, max
    trig_nco: float = 0.12         # 3-mo avg annualised net loss / pool balance, max
    trig_xs: float = 0.00          # 3-mo avg annualised excess spread, min (must stay positive)

    def as_dict(self):
        return asdict(self)


def roll3(x: np.ndarray) -> np.ndarray:
    """Trailing 3-month mean along the last axis (shorter window at the start)."""
    c = np.cumsum(x, axis=-1)
    out = c.copy()
    out[..., 3:] = c[..., 3:] - c[..., :-3]
    n = np.minimum(np.arange(1, x.shape[-1] + 1), 3)
    return out / n


def borrowing_base(elig, elig_fg, elig_60, terms: FacilityTerms):
    excess_fg = np.maximum(elig_fg - terms.cap_fg * elig, 0)
    excess_60 = np.maximum(elig_60 - terms.cap_60m * elig, 0)
    adj = elig - excess_fg - excess_60
    return terms.advance_rate * adj, excess_fg, excess_60


def run_facility(proj: dict, start: dict, terms: FacilityTerms) -> dict:
    """Apply facility terms to an engine projection (arrays of shape (paths, horizon)).

    ``start`` holds the opening eligible balances (scalars) used for the initial draw.
    """
    bb0, _, _ = borrowing_base(start["elig"], start["elig_fg"], start["elig_60"], terms)
    bb, xfg, x60 = borrowing_base(proj["elig"], proj["elig_fg"], proj["elig_60"], terms)
    n_paths, H = bb.shape
    adv = np.zeros_like(bb)
    prev = np.full(n_paths, float(bb0))
    pool_prev = np.full(n_paths, float(start["pool"]))
    cof = np.zeros_like(bb)
    serv = np.zeros_like(bb)
    paydown = np.zeros_like(bb)
    for t in range(H):
        cof[:, t] = prev * terms.cost_of_funds / 12
        serv[:, t] = pool_prev * terms.servicing_fee / 12
        adv[:, t] = np.minimum(prev, bb[:, t])
        paydown[:, t] = prev - adv[:, t]
        prev = adv[:, t]
        pool_prev = proj["bal_total"][:, t]
    pool_avg = (np.concatenate([np.full((n_paths, 1), float(start["pool"])), proj["bal_total"][:, :-1]], 1)
                + proj["bal_total"]) / 2
    pool_avg = np.maximum(pool_avg, 1e-9)
    principal_cash = proj["sched_prin"] + proj["prepay"] + proj["recovery"]
    dq60 = (proj["bal_D3"] + proj["bal_D4"]) / np.maximum(proj["bal_total"], 1e-9)
    nco = proj["net_loss"] / pool_avg * 12
    xs = (proj["interest"] - cof - serv - proj["net_loss"]) / pool_avg * 12
    tests = {"dq60": roll3(dq60), "nco": roll3(nco), "xs": roll3(xs)}
    breach = {
        "dq60": tests["dq60"] > terms.trig_dq60,
        "nco": tests["nco"] > terms.trig_nco,
        "xs": tests["xs"] < terms.trig_xs,
    }
    breach["any"] = breach["dq60"] | breach["nco"] | breach["xs"]
    return {
        "bb0": float(bb0), "borrowing_base": bb, "advance": adv, "paydown": paydown,
        "excess_fg": xfg, "excess_60": x60, "principal_cash": principal_cash,
        "cash_shortfall": np.maximum(paydown - principal_cash, 0),
        "cof": cof, "servicing": serv, "tests": tests, "breach": breach,
        "headroom": {
            "dq60": terms.trig_dq60 - tests["dq60"],
            "nco": terms.trig_nco - tests["nco"],
            "xs": tests["xs"] - terms.trig_xs,
        },
    }


def summary_table(fac: dict, proj: dict, months: pd.Index, path: int = 0) -> pd.DataFrame:
    return pd.DataFrame({
        "pool_balance": proj["bal_total"][path],
        "eligible": proj["elig"][path],
        "excess_conc_fg": fac["excess_fg"][path],
        "excess_conc_60m": fac["excess_60"][path],
        "borrowing_base": fac["borrowing_base"][path],
        "advance_outstanding": fac["advance"][path],
        "required_paydown": fac["paydown"][path],
        "principal_collections": fac["principal_cash"][path],
        "dq60_3m": fac["tests"]["dq60"][path],
        "nco_3m_ann": fac["tests"]["nco"][path],
        "excess_spread_3m_ann": fac["tests"]["xs"][path],
        "breach_any": fac["breach"]["any"][path],
    }, index=months)
