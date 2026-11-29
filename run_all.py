"""Run the full pipeline: data -> panel -> forecasts -> facility -> Monte Carlo -> economics.

Usage:  python run_all.py            (downloads the data on first run)
Outputs: outputs/*.csv, outputs/results.json, figures/*.png
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from npf import data, panel, rollrate, facility as fac, montecarlo as mc, economics as eco, charts  # noqa: E402

RAW = ROOT / "data_raw" / "LoanStats3a.csv"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
CUTOFF = 2011 * 12 + 11      # Dec 2011: last origination month in the file
H_BACKTEST = 12
H_FORECAST = 24
SCENARIOS = {"Base": (1.0, 1.0), "Downside": (1.5, 0.85), "Severe": (2.0, 0.70)}
N_PATHS = 10_000


def get_data() -> Path:
    if not RAW.exists():
        RAW.parent.mkdir(exist_ok=True)
        print(f"downloading {data.RAW_URL}")
        urllib.request.urlretrieve(data.RAW_URL, RAW)
    got = data.sha256(RAW)
    if got != data.RAW_SHA256:
        raise SystemExit(f"checksum mismatch: {got}")
    return RAW


def months(start: int, h: int) -> pd.Index:
    return pd.Index([data.index_to_period(m) for m in range(start + 1, start + h + 1)], name="month")


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    raw = data.load_raw(get_data())
    loans_all = data.clean(raw, grades=None)
    loans = loans_all[loans_all["grade"].isin(data.NON_PRIME_GRADES)].copy()
    P_all = panel.build_panel(loans_all)
    loans = loans.reset_index(drop=True)
    P = panel.build_panel(loans)
    R = {"data": {
        "loans_all_grades": int(len(loans_all)), "loans_non_prime": int(len(loans)),
        "funded_non_prime": float(loans["funded_amnt"].sum()),
        "lifetime_default_rate_non_prime": float(loans["charged_off"].mean()),
        "loan_months": int(len(P)),
        "first_issue": data.index_to_period(int(loans["issue_m"].min())),
        "last_issue": data.index_to_period(int(loans["issue_m"].max())),
    }}

    # ---------------- Module 1: forecasting ----------------
    snap = panel.snapshot(loans, P, CUTOFF)
    hz = rollrate.estimate_hazards(P, CUTOFF)
    coh = rollrate.build_cohorts(snap)
    R["snapshot"] = {"open_loans": int(len(snap)), "pool_balance": float(snap["balance"].sum()),
                     "by_state": snap.groupby("state")["balance"].sum().to_dict()}

    # roll-rate matrix (training window, dollar-weighted, one-month transitions)
    tr = P[P["cal_m"] <= CUTOFF].copy()
    tr["prev"] = tr.groupby("loan_idx")["state"].shift(1).fillna("C")
    w = tr.pivot_table(index="prev", columns="state", values="bal_start", aggfunc="sum", fill_value=0)
    order = ["C", "D1", "D2", "D3", "D4"]
    cols = ["C", "D1", "D2", "D3", "D4", "CO", "P", "M"]
    rr = w.reindex(index=order, columns=cols, fill_value=0)
    rr = rr.div(rr.sum(axis=1), axis=0)
    rr.to_csv(OUT / "roll_rate_matrix.csv")
    R["roll_rate"] = {"current_to_30": float(rr.loc["C", "D1"]), "current_to_prepay": float(rr.loc["C", "P"])}

    # backtest: forecast 2012 from Dec 2011 using only data through Dec 2011
    f = rollrate.run(coh, hz, H_BACKTEST)
    a = rollrate.actuals(P, CUTOFF, H_BACKTEST)
    bt = pd.DataFrame(index=months(CUTOFF, H_BACKTEST))
    for k in ["net_loss", "gross_co", "prepay", "interest", "bal_total"]:
        bt[f"fcst_{k}"] = f[k][0]
        bt[f"act_{k}"] = a[k].to_numpy()
    bt["fcst_dq30"] = f["bal_D2"][0] + f["bal_D3"][0] + f["bal_D4"][0]
    bt["act_dq30"] = (a["bal_D2"] + a["bal_D3"] + a["bal_D4"]).to_numpy()
    bt.to_csv(OUT / "backtest_2012.csv")

    def err(k):
        fc, ac = bt[f"fcst_{k}"], bt[f"act_{k}"]
        return {"forecast": float(fc.sum()), "actual": float(ac.sum()),
                "total_error_pct": float(fc.sum() / ac.sum() - 1),
                "monthly_mape": float((abs(fc - ac) / ac).mean())}
    R["backtest"] = {k: err(k) for k in ["net_loss", "gross_co", "prepay", "interest"]}
    R["backtest"]["ending_balance"] = {
        "forecast": float(bt["fcst_bal_total"].iloc[-1]), "actual": float(bt["act_bal_total"].iloc[-1]),
        "error_pct": float(bt["fcst_bal_total"].iloc[-1] / bt["act_bal_total"].iloc[-1] - 1)}

    # 24-month scenarios + 24-month actual for reference
    a24 = rollrate.actuals(P, CUTOFF, H_FORECAST)
    scen = {n: rollrate.run(coh, hz, H_FORECAST, d, p) for n, (d, p) in SCENARIOS.items()}
    sc = pd.DataFrame(index=months(CUTOFF, H_FORECAST))
    for n, s in scen.items():
        sc[f"{n}_balance"] = s["bal_total"][0]
        sc[f"{n}_net_loss"] = s["net_loss"][0]
    sc["Actual_balance"] = a24["bal_total"].to_numpy()
    sc["Actual_net_loss"] = a24["net_loss"].to_numpy()
    sc.to_csv(OUT / "scenarios_24m.csv")
    pool0 = R["snapshot"]["pool_balance"]
    R["scenarios"] = {n: {"cum_net_loss": float(s["net_loss"][0].sum()),
                          "cum_net_loss_pct_pool": float(s["net_loss"][0].sum() / pool0),
                          "ending_balance": float(s["bal_total"][0][-1])} for n, s in scen.items()}
    R["scenarios"]["Actual"] = {"cum_net_loss": float(a24["net_loss"].sum()),
                                "cum_net_loss_pct_pool": float(a24["net_loss"].sum() / pool0)}

    # ---------------- Module 2: capital markets ----------------
    T = fac.FacilityTerms()
    el = snap[snap["state"].isin(["C", "D1"])]
    start = {"elig": float(el["balance"].sum()),
             "elig_fg": float(el.loc[el["grade"].isin(["F", "G"]), "balance"].sum()),
             "elig_60": float(el.loc[el["term"] == 60, "balance"].sum()),
             "pool": pool0}
    fac_res = {n: fac.run_facility(s, start, T) for n, s in scen.items()}
    for n, fr in fac_res.items():
        fac.summary_table(fr, scen[n], months(CUTOFF, H_FORECAST)).to_csv(OUT / f"facility_{n.lower()}.csv")

    def first_breach(fr, key):
        b = np.where(fr["breach"][key][0])[0]
        return data.index_to_period(CUTOFF + 1 + int(b[0])) if len(b) else None
    R["facility"] = {"terms": T.as_dict(), "opening": start,
                     "opening_borrowing_base": fac_res["Base"]["bb0"],
                     "opening_excess_concentration_60m": float(max(start["elig_60"] - T.cap_60m * start["elig"], 0)),
                     "opening_excess_concentration_fg": float(max(start["elig_fg"] - T.cap_fg * start["elig"], 0))}
    for n, fr in fac_res.items():
        R["facility"][n] = {
            "first_breach": {k: first_breach(fr, k) for k in ["dq60", "nco", "xs", "any"]},
            "peak_dq60": float(fr["tests"]["dq60"][0].max()),
            "peak_nco": float(fr["tests"]["nco"][0].max()),
            "min_excess_spread": float(fr["tests"]["xs"][0].min()),
            "min_headroom": {k: float(v[0].min()) for k, v in fr["headroom"].items()},
            "max_cash_shortfall": float(fr["cash_shortfall"][0].max()),
        }

    # Monte Carlo stress of covenant headroom
    dm, pm = mc.simulate_multipliers(N_PATHS, H_FORECAST)
    sim = rollrate.run(coh, hz, H_FORECAST, dm, pm)
    fsim = fac.run_facility(sim, start, T)
    R["monte_carlo"] = {
        "paths": N_PATHS, "phi": 0.85, "sigma": 0.12, "beta": 0.5,
        "p_breach_12m": {k: mc.breach_probability(fsim["breach"][k], 12) for k in ["dq60", "nco", "xs", "any"]},
        "p_breach_24m": {k: mc.breach_probability(fsim["breach"][k], 24) for k in ["dq60", "nco", "xs", "any"]},
        "cum_net_loss_pct_pool": {q: float(np.quantile(sim["net_loss"].sum(1) / pool0, x))
                                  for q, x in [("p05", .05), ("p50", .5), ("p95", .95), ("p99", .99)]},
    }
    # antithetic vs plain: standard error of the breach-probability estimate
    hits = fsim["breach"]["any"][:, :24].any(1).astype(float)
    half = N_PATHS // 2
    pair_mean = (hits[:half] + hits[half:]) / 2
    se_anti = pair_mean.std(ddof=1) / np.sqrt(half)
    se_plain = hits.std(ddof=1) / np.sqrt(N_PATHS)
    R["monte_carlo"]["se_breach_any_24m"] = {"antithetic": float(se_anti), "iid_equivalent": float(se_plain)}
    q = np.quantile(fsim["tests"]["nco"], [.05, .5, .95], axis=0)
    pd.DataFrame(q.T, columns=["p05", "p50", "p95"], index=months(CUTOFF, H_FORECAST)).to_csv(OUT / "mc_nco_fan.csv")

    # ---------------- Module 3: portfolio analytics ----------------
    con = eco.connect(loans_all, P_all)
    args = dict(cof=T.cost_of_funds, adv=T.advance_rate, serv=T.servicing_fee)
    ue = {}
    for name, seg in [("grade", "grade"), ("term", "CAST(term AS VARCHAR) || '-month'"),
                      ("purpose", "purpose"), ("grade_term", "grade || ' / ' || CAST(term AS VARCHAR) || 'm'")]:
        ue[name] = eco.unit_economics(con, seg, **args)
        ue[name].to_csv(OUT / f"unit_economics_{name}.csv", index=False)
    # non-prime only by purpose (merchant/product stand-in)
    con_np = eco.connect(loans, P)
    ue["purpose_np"] = eco.unit_economics(con_np, "purpose", **args).sort_values("ncf_per_dollar")
    ue["purpose_np"].to_csv(OUT / "unit_economics_purpose_nonprime.csv", index=False)
    chk = eco.check_match(ue["grade"], eco.unit_economics_pandas(loans_all, P_all, "grade", **args))
    vint = eco.vintage_curves(con_np)
    vint.to_csv(OUT / "vintage_curves.csv", index=False)
    g = ue["grade"].set_index("segment")
    npp = ue["purpose_np"].set_index("segment")
    R["unit_economics"] = {
        "sql_vs_pandas_max_abs_diff": chk,
        "ncf_per_dollar_by_grade": g["ncf_per_dollar"].to_dict(),
        "ncf_return_on_avg_balance_by_grade": g["ncf_return_on_avg_balance"].to_dict(),
        "default_rate_by_grade": g["default_rate"].to_dict(),
        "nonprime_purpose_worst": npp["ncf_per_dollar"].head(3).to_dict(),
        "nonprime_purpose_best": npp["ncf_per_dollar"].tail(3).to_dict(),
        "nonprime_purpose_funded": npp["funded"].to_dict(),
    }
    np_total = con_np.execute(
        (eco.SQL_DIR / "unit_economics.sql").read_text().format(segment="'C-G'", **args)).df().iloc[0]
    R["unit_economics"]["nonprime_total"] = {k: float(np_total[k]) for k in
                                             ["ncf_per_dollar", "ncf_return_on_avg_balance", "default_rate"]}
    vlast = vint.sort_values("mob").groupby("vintage").last()["cum_net_loss_rate"]
    R["vintages_lifetime_cnl"] = {int(k): float(v) for k, v in vlast.items()}

    (OUT / "results.json").write_text(json.dumps(R, indent=2, default=float))
    charts.make_all(OUT, FIG, R)
    print(json.dumps(R, indent=2, default=float)[:4000])


if __name__ == "__main__":
    main()
