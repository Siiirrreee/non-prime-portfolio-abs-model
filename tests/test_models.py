"""Unit tests on small synthetic books (no download needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from npf import panel, rollrate, facility as fac, montecarlo as mc, economics as eco  # noqa: E402


def toy_loans():
    # issue Jan-2010 (month index 2010*12)
    i0 = 2010 * 12
    rows = [
        # id, funded, term, rate, grade, last_m offset, charged_off, rec_prncp, rec_int, recoveries
        (1, 10_000, 36, 0.15, "C", 36, 0, 10_000, 2_480, 0),   # matured
        (2, 10_000, 36, 0.15, "C", 12, 0, 10_000, 1_200, 0),   # prepaid at month 12
        (3, 10_000, 36, 0.20, "E", 6, 1, 1_500, 900, 400),     # stops paying after month 6
        (4, 5_000, 60, 0.18, "D", 20, 0, 5_000, 1_300, 0),     # prepaid at month 20
    ]
    df = pd.DataFrame(rows, columns=["id", "funded_amnt", "term", "int_rate", "grade", "off",
                                     "charged_off", "total_rec_prncp", "total_rec_int", "recoveries"])
    df["issue_m"] = i0
    df["last_m"] = i0 + df["off"]
    df["total_rec_late_fee"] = 0.0
    df["collection_recovery_fee"] = 0.0
    df["net_recovery"] = df["recoveries"]
    df["principal_loss"] = np.where(df["charged_off"] == 1, df["funded_amnt"] - df["total_rec_prncp"], 0.0)
    df["purpose"] = "debt_consolidation"
    return df.drop(columns="off")


def test_sched_balance_amortises_to_zero():
    b = panel.sched_balance(10_000, 0.12, 36, np.arange(37))
    assert b[0] == pytest.approx(10_000)
    assert b[-1] == pytest.approx(0, abs=1e-6)
    assert np.all(np.diff(b) < 0)


def test_panel_states():
    P = panel.build_panel(toy_loans())
    s = P.groupby("id")["state"].apply(list)
    assert s[1][-1] == "M"
    assert s[2][-1] == "P" and len(s[2]) == 12
    assert s[3][6:] == ["D1", "D2", "D3", "D4", "CO"]
    assert P.loc[(P["id"] == 3) & (P["state"] == "CO"), "gross_co"].iloc[0] == 8_500


def test_panel_balance_frozen_while_delinquent():
    P = panel.build_panel(toy_loans())
    d = P[(P["id"] == 3) & P["state"].isin(["D1", "D2", "D3", "D4"])]
    assert d["bal_end"].nunique() == 1


def test_engine_conserves_balance():
    coh = pd.DataFrame({"grade": ["C"], "term": [36], "issue_m": [0], "mob": [3],
                        "C": [1_000_000.0], "D1": [0.0], "D2": [0.0], "D3": [0.0], "D4": [0.0],
                        "rate": [0.15], "fg": [False]})
    hz = rollrate.Hazards({}, {}, {}, {}, {"C": 0.01}, {"C": 0.02}, {"C": 1.0}, {"C": 0.1})
    out = rollrate.run(coh, hz, 6)
    start = 1_000_000.0
    leaving = out["exposure"].sum() + out["prepay"].sum() + out["sched_prin"].sum()
    assert start - leaving == pytest.approx(out["bal_total"][0, -1], rel=1e-9)
    # nothing charges off until a defaulted dollar has rolled through D1-D4
    assert np.all(out["exposure"][0, :4] == 0) and out["exposure"][0, 4] > 0


def test_higher_default_multiplier_means_more_loss():
    coh = pd.DataFrame({"grade": ["E"], "term": [36], "issue_m": [0], "mob": [1],
                        "C": [1e6], "D1": [0.0], "D2": [0.0], "D3": [0.0], "D4": [0.0],
                        "rate": [0.2], "fg": [False]})
    hz = rollrate.Hazards({}, {}, {}, {}, {"E": 0.01}, {"E": 0.01}, {"E": 1.0}, {"E": 0.1})
    base = rollrate.run(coh, hz, 12, 1.0)["net_loss"].sum()
    stress = rollrate.run(coh, hz, 12, 2.0)["net_loss"].sum()
    assert stress > 1.9 * base


def test_borrowing_base_concentration_haircut():
    T = fac.FacilityTerms(advance_rate=0.8, cap_fg=0.1, cap_60m=1.0)
    bb, xfg, _ = fac.borrowing_base(np.array([100.0]), np.array([30.0]), np.array([0.0]), T)
    assert xfg[0] == pytest.approx(20.0)
    assert bb[0] == pytest.approx(0.8 * 80.0)


def test_roll3():
    x = np.array([[3.0, 6.0, 9.0, 12.0]])
    assert np.allclose(fac.roll3(x), [[3.0, 4.5, 6.0, 9.0]])


def test_multipliers_mean_near_one_and_antithetic():
    dm, pm = mc.simulate_multipliers(20_000, 12, seed=1)
    assert abs(dm.mean() - 1) < 0.01
    half = 10_000
    pair_sum = np.log(dm[:half]) + np.log(dm[half:])   # shocks cancel within a pair
    assert pair_sum.std(axis=0).max() < 1e-12
    assert (pm < 1).mean() == pytest.approx((dm > 1).mean(), abs=1e-9)


def test_sql_matches_pandas():
    L = toy_loans()
    P = panel.build_panel(L)
    con = eco.connect(L, P)
    s = eco.unit_economics(con, "grade", cof=0.06, adv=0.85, serv=0.01)
    p = eco.unit_economics_pandas(L, P, "grade", cof=0.06, adv=0.85, serv=0.01)
    assert eco.check_match(s, p) < 1e-12
