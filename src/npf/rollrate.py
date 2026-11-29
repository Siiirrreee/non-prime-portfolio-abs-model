"""Roll-rate (Markov) forecasting engine.

States: C (current) -> D1 -> D2 -> D3 -> D4 -> CO, with exits to P (prepaid) and
scheduled amortization. Default-onset and prepay hazards are estimated from the
panel by grade x term x months-on-book bucket (dollar-weighted), with fallbacks
when a cell is thin. The engine runs on cohorts (grade, term, issue month) and is
vectorised across Monte Carlo paths.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .panel import MOB_LABELS, mob_bucket, sched_balance

MIN_EXPOSURE = 250_000.0


@dataclass
class Hazards:
    default: dict           # (grade, term, mobb) -> hazard
    prepay: dict
    default_g: dict         # (grade, mobb) fallback
    prepay_g: dict
    default_grade: dict     # grade fallback
    prepay_grade: dict
    co_ratio: dict          # grade -> actual principal loss / scheduled exposure
    recovery_rate: dict     # grade -> net recovery / principal loss

    def lookup(self, kind: str, grade: str, term: int, mobb: str) -> float:
        a, b, c = (self.default, self.default_g, self.default_grade) if kind == "d" else \
                  (self.prepay, self.prepay_g, self.prepay_grade)
        if (grade, term, mobb) in a:
            return a[(grade, term, mobb)]
        if (grade, mobb) in b:
            return b[(grade, mobb)]
        return c[grade]


def _rates(rows: pd.DataFrame, keys: list[str]):
    at_risk = rows[rows["state"].isin(["C", "D1", "P", "M"])]
    g = at_risk.groupby(keys)
    expo = g["bal_start"].sum()
    d = at_risk[at_risk["state"] == "D1"].groupby(keys)["bal_start"].sum().reindex(expo.index, fill_value=0)
    surv = at_risk[at_risk["state"].isin(["C", "P"])].groupby(keys)["bal_start"].sum().reindex(expo.index, fill_value=0)
    p = at_risk[at_risk["state"] == "P"].groupby(keys)["bal_start"].sum().reindex(expo.index, fill_value=0)
    ok = expo >= MIN_EXPOSURE
    hd = (d / expo)[ok]
    hp = (p / surv.where(surv > 0))[ok].fillna(0)
    key = (lambda i: i if isinstance(i, tuple) else i)
    return {key(i): float(v) for i, v in hd.items()}, {key(i): float(v) for i, v in hp.items()}


def estimate_hazards(panel: pd.DataFrame, through_m: int | None = None) -> Hazards:
    rows = panel if through_m is None else panel[panel["cal_m"] <= through_m]
    d3, p3 = _rates(rows, ["grade", "term", "mob_bucket"])
    d2, p2 = _rates(rows, ["grade", "mob_bucket"])
    d1, p1 = _rates(rows, ["grade"])
    co = rows[rows["state"] == "CO"].groupby("grade")
    co_ratio = (co["gross_co"].sum() / co["exposure"].sum()).to_dict()
    rec = (co["recovery"].sum() / co["gross_co"].sum()).to_dict()
    return Hazards(d3, p3, d2, p2, d1, p1, co_ratio, rec)


def build_cohorts(snap: pd.DataFrame) -> pd.DataFrame:
    """Aggregate an open-book snapshot into cohorts with balances by state."""
    s = snap.copy()
    s["w_rate"] = s["int_rate"] * s["balance"]
    piv = s.pivot_table(index=["grade", "term", "issue_m", "mob"], columns="state",
                        values="balance", aggfunc="sum", fill_value=0.0)
    for st in ["C", "D1", "D2", "D3", "D4"]:
        if st not in piv:
            piv[st] = 0.0
    rate = s.groupby(["grade", "term", "issue_m", "mob"]).apply(
        lambda x: x["w_rate"].sum() / max(x["balance"].sum(), 1e-9), include_groups=False)
    piv["rate"] = rate
    piv["fg"] = piv.index.get_level_values("grade").isin(["F", "G"])
    return piv.reset_index()


def run(cohorts: pd.DataFrame, hz: Hazards, horizon: int,
        d_mult: np.ndarray | float = 1.0, p_mult: np.ndarray | float = 1.0) -> dict:
    """Project the cohorts forward. Multipliers may be (paths, horizon) arrays.

    Returns monthly aggregates with shape (paths, horizon).
    """
    c = cohorts
    nC = len(c)
    d_mult = np.atleast_2d(np.asarray(d_mult, dtype=float))
    p_mult = np.atleast_2d(np.asarray(p_mult, dtype=float))
    n_paths = max(d_mult.shape[0], p_mult.shape[0])
    if d_mult.shape[1] == 1:
        d_mult = np.repeat(d_mult, horizon, axis=1)
    if p_mult.shape[1] == 1:
        p_mult = np.repeat(p_mult, horizon, axis=1)

    grade = c["grade"].to_numpy()
    term = c["term"].to_numpy()
    mob0 = c["mob"].to_numpy()
    rate = c["rate"].to_numpy()
    fg = c["fg"].to_numpy()
    t60 = term == 60
    co_r = np.array([hz.co_ratio.get(g, 1.0) for g in grade])
    rr = np.array([hz.recovery_rate.get(g, 0.0) for g in grade])

    hd = np.zeros((horizon, nC))
    hp = np.zeros((horizon, nC))
    am = np.zeros((horizon, nC))
    cache = {}
    for t in range(horizon):
        mob = mob0 + t + 1
        mobb = mob_bucket(pd.Series(mob)).to_numpy()
        for j in range(nC):
            key = (grade[j], int(term[j]), mobb[j])
            if key not in cache:
                cache[key] = (hz.lookup("d", *key), hz.lookup("p", *key))
            hd[t, j], hp[t, j] = cache[key]
        b0 = sched_balance(1.0, rate, term, mob - 1)
        b1 = sched_balance(1.0, rate, term, mob)
        am[t] = np.where(b0 > 1e-12, 1 - b1 / np.maximum(b0, 1e-12), 1.0)

    C = np.repeat(c["C"].to_numpy()[None, :], n_paths, axis=0)
    D = [np.repeat(c[s].to_numpy()[None, :], n_paths, axis=0) for s in ["D1", "D2", "D3", "D4"]]
    keys = ["exposure", "gross_co", "recovery", "net_loss", "prepay", "sched_prin", "interest",
            "bal_C", "bal_D1", "bal_D2", "bal_D3", "bal_D4", "bal_total",
            "elig", "elig_fg", "elig_60", "default_onset"]
    out = {k: np.zeros((n_paths, horizon)) for k in keys}
    for t in range(horizon):
        h_d = np.minimum(hd[t][None, :] * d_mult[:, t:t + 1], 1.0)
        h_p = np.minimum(hp[t][None, :] * p_mult[:, t:t + 1], 1.0)
        d = C * h_d
        rem = C - d
        p = rem * h_p
        rem2 = rem - p
        sp = rem2 * am[t][None, :]
        interest = rem * rate[None, :] / 12
        co_expo = D[3]
        gross = co_expo * co_r[None, :]
        rec = gross * rr[None, :]
        D = [d, D[0], D[1], D[2]]
        C = rem2 - sp
        out["exposure"][:, t] = co_expo.sum(1)
        out["gross_co"][:, t] = gross.sum(1)
        out["recovery"][:, t] = rec.sum(1)
        out["net_loss"][:, t] = (gross - rec).sum(1)
        out["prepay"][:, t] = p.sum(1)
        out["sched_prin"][:, t] = sp.sum(1)
        out["interest"][:, t] = interest.sum(1)
        out["default_onset"][:, t] = d.sum(1)
        out["bal_C"][:, t] = C.sum(1)
        for i, s in enumerate(["bal_D1", "bal_D2", "bal_D3", "bal_D4"]):
            out[s][:, t] = D[i].sum(1)
        out["bal_total"][:, t] = C.sum(1) + sum(x.sum(1) for x in D)
        elig = C + D[0]
        out["elig"][:, t] = elig.sum(1)
        out["elig_fg"][:, t] = elig[:, fg].sum(1)
        out["elig_60"][:, t] = elig[:, t60].sum(1)
    return out


def actuals(panel: pd.DataFrame, start_m: int, horizon: int) -> pd.DataFrame:
    """Reconstructed actuals by calendar month for the book open at ``start_m``."""
    open_ids = panel.loc[panel["cal_m"] > start_m, "loan_idx"].unique()
    p = panel[panel["loan_idx"].isin(open_ids) & (panel["cal_m"] > start_m)
              & (panel["cal_m"] <= start_m + horizon)]
    g = p.groupby("cal_m")
    a = pd.DataFrame({
        "exposure": g["exposure"].sum(),
        "gross_co": g["gross_co"].sum(),
        "recovery": g["recovery"].sum(),
        "prepay": p[p["state"] == "P"].groupby("cal_m")["prepay_prin"].sum(),
        "interest": g["interest"].sum(),
    }).fillna(0)
    a["net_loss"] = a["gross_co"] - a["recovery"]
    for s in ["C", "D1", "D2", "D3", "D4"]:
        a[f"bal_{s}"] = p[p["state"] == s].groupby("cal_m")["bal_end"].sum()
    a = a.fillna(0)
    a["bal_total"] = a[[f"bal_{s}" for s in ["C", "D1", "D2", "D3", "D4"]]].sum(1)
    return a.reindex(range(start_m + 1, start_m + horizon + 1), fill_value=0)
