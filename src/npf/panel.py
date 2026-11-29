"""Reconstruct a monthly loan-level performance panel.

Rules (the public file has no payment history, so these are stated assumptions):
* A loan is Current from issue until its last payment month.
* Fully Paid loans exit at the last payment month: Prepaid (P) if that is more than
  one month before scheduled maturity, otherwise Matured (M).
* Charged Off loans stop paying after the last payment month, then roll one bucket
  a month: D1 (1-30 DPD), D2 (31-60), D3 (61-90), D4 (91-120), then charge off (CO).
  Lending Club charged loans off at about 150 days past due. Cures cannot be seen
  in this file, so the reconstructed pipeline has none.
* Balances follow the scheduled amortization (partial prepayments are ignored).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STATES = ["C", "D1", "D2", "D3", "D4", "CO", "P", "M"]
MOB_BUCKETS = [0, 6, 12, 24, 36, 48, 999]
MOB_LABELS = ["01-06", "07-12", "13-24", "25-36", "37-48", "49+"]


def sched_balance(principal, rate, term, k):
    """Scheduled balance after k payments (vectorised)."""
    principal, rate, term, k = map(np.asarray, (principal, rate, term, k))
    i = rate / 12.0
    k = np.clip(k, 0, term)
    with np.errstate(divide="ignore", invalid="ignore"):
        growth_k = (1 + i) ** k
        growth_n = (1 + i) ** term
        bal = principal * (growth_n - growth_k) / (growth_n - 1)
    bal = np.where(i == 0, principal * (1 - k / term), bal)
    return np.maximum(bal, 0.0)


def mob_bucket(mob):
    return pd.cut(mob, MOB_BUCKETS, labels=MOB_LABELS, right=True).astype(str)


def build_panel(loans: pd.DataFrame) -> pd.DataFrame:
    """One row per loan per month on book (k = 1..exit)."""
    L = loans.copy()
    last = (L["last_m"] - L["issue_m"]).astype("float")
    last = last.fillna(0).clip(lower=0).astype(int)
    co = L["charged_off"].to_numpy() == 1
    last_pay = np.where(co, last, np.maximum(last, 1))
    exit_k = np.where(co, last_pay + 5, last_pay)
    n = exit_k
    idx = np.repeat(np.arange(len(L)), n)
    k = np.concatenate([np.arange(1, m + 1) for m in n])

    lp = last_pay[idx]
    is_co = co[idx]
    term = L["term"].to_numpy()[idx]
    state = np.full(len(idx), "C", dtype=object)
    # charged-off pipeline
    for j, s in enumerate(["D1", "D2", "D3", "D4", "CO"], start=1):
        state[is_co & (k == lp + j)] = s
    # paid loans exit
    paid_exit = (~is_co) & (k == lp)
    prepaid = paid_exit & (lp < term - 1)
    state[prepaid] = "P"
    state[paid_exit & ~prepaid] = "M"

    P = pd.DataFrame({
        "loan_idx": idx,
        "id": L["id"].to_numpy()[idx],
        "k": k,
        "cal_m": L["issue_m"].to_numpy()[idx] + k,
        "state": state,
        "grade": L["grade"].to_numpy()[idx],
        "term": term,
        "rate": L["int_rate"].to_numpy()[idx],
        "funded": L["funded_amnt"].to_numpy()[idx],
    })
    # balance at start of month (after k-1 payments) and end of month
    frozen_k = np.where(is_co & (k > lp), lp, k)          # delinquent loans stop amortising
    P["bal_start"] = sched_balance(P["funded"], P["rate"], P["term"], np.minimum(k - 1, frozen_k))
    P["bal_end"] = np.where(np.isin(state, ["P", "M", "CO"]), 0.0,
                            sched_balance(P["funded"], P["rate"], P["term"], frozen_k))
    P["exposure"] = np.where(state == "CO", P["bal_start"], 0.0)
    P["interest"] = np.where(np.isin(state, ["C", "P", "M"]), P["bal_start"] * P["rate"] / 12, 0.0)
    P["sched_prin"] = np.where(state == "C", P["bal_start"] - P["bal_end"], 0.0)
    P["prepay_prin"] = np.where(np.isin(state, ["P", "M"]), P["bal_start"], 0.0)
    # actual principal loss and net recovery booked in the charge-off month
    loss = L["principal_loss"].to_numpy()[idx]
    rec = L["net_recovery"].to_numpy()[idx]
    P["gross_co"] = np.where(state == "CO", loss, 0.0)
    P["recovery"] = np.where(state == "CO", rec, 0.0)
    P["mob_bucket"] = mob_bucket(P["k"])
    return P


def snapshot(loans: pd.DataFrame, panel: pd.DataFrame, cal_m: int) -> pd.DataFrame:
    """State and balance of every open loan at the end of calendar month ``cal_m``."""
    issued = loans[loans["issue_m"] <= cal_m]
    rows = panel[panel["cal_m"] == cal_m].set_index("loan_idx")
    new = issued.index.difference(panel.loc[panel["cal_m"] <= cal_m, "loan_idx"].unique())
    out = []
    for li in issued.index:
        if li in rows.index:
            r = rows.loc[li]
            if r["state"] in ("CO", "P", "M"):
                continue
            out.append((li, r["state"], r["bal_end"], int(r["k"])))
        elif li in new:  # issued this month, not yet on panel
            out.append((li, "C", float(issued.at[li, "funded_amnt"]), 0))
    S = pd.DataFrame(out, columns=["loan_idx", "state", "balance", "mob"]).set_index("loan_idx")
    cols = ["grade", "term", "int_rate", "funded_amnt", "issue_m", "purpose", "id"]
    return S.join(loans[cols])
