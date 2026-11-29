"""Static charts for the README (matplotlib, light theme)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402
import pandas as pd  # noqa: E402

S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CRIT = "#ec4647"
SEQ = ["#b9d6f6", "#8bbcef", "#5a9fe7", "#257de0", "#1a5aa6"]   # one-hue ramp, light -> dark

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "legend.frameon": False, "figure.dpi": 150, "lines.linewidth": 2,
})
PCT = mt.PercentFormatter(1.0, decimals=0)
MUSD = mt.FuncFormatter(lambda x, _: f"${x/1e6:,.0f}M")
KUSD = mt.FuncFormatter(lambda x, _: f"${x/1e6:,.1f}M")


def _x(ix):
    return pd.to_datetime(pd.Index(ix) + "-01")


def make_all(out: Path, fig: Path, R: dict):
    # 1. vintage curves
    v = pd.read_csv(out / "vintage_curves.csv")
    f, ax = plt.subplots(figsize=(7, 3.8))
    for c, (yr, d) in zip(SEQ, v.groupby("vintage")):
        ax.plot(d["mob"], d["cum_net_loss_rate"], color=c, label=str(yr))
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Months on book")
    ax.set_ylim(0, v["cum_net_loss_rate"].max() * 1.08)
    ax.set_title("Cumulative net loss by vintage, grades C–G")
    ax.legend(title="Vintage", ncol=1, loc="lower right", fontsize=8)
    f.tight_layout(); f.savefig(fig / "vintage_curves.png"); plt.close(f)

    # 2. backtest
    b = pd.read_csv(out / "backtest_2012.csv", index_col=0)
    x = _x(b.index)
    f, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, k, t, fmt in [(axs[0], "net_loss", "Monthly net charge-offs", KUSD),
                          (axs[1], "prepay", "Monthly prepayments", KUSD)]:
        ax.plot(x, b[f"act_{k}"], color=INK2, label="Actual")
        ax.plot(x, b[f"fcst_{k}"], color=S1, ls="--", label="Forecast (Dec-2011 data)")
        ax.yaxis.set_major_formatter(fmt); ax.set_title(t + ", 2012")
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
        ax.set_ylim(bottom=0)
    axs[0].legend(loc="lower right", fontsize=8)
    f.tight_layout(); f.savefig(fig / "backtest_2012.png"); plt.close(f)

    # 3. scenarios
    s = pd.read_csv(out / "scenarios_24m.csv", index_col=0)
    x = _x(s.index)
    f, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for n, c in [("Base", S1), ("Downside", S2), ("Severe", S4)]:
        axs[0].plot(x, s[f"{n}_balance"], color=c, label=n)
        axs[1].plot(x, s[f"{n}_net_loss"].cumsum() / R["snapshot"]["pool_balance"], color=c, label=n)
    axs[0].plot(x, s["Actual_balance"], color=INK2, ls=":", label="Actual")
    axs[1].plot(x, s["Actual_net_loss"].cumsum() / R["snapshot"]["pool_balance"], color=INK2, ls=":", label="Actual")
    axs[0].yaxis.set_major_formatter(MUSD); axs[0].set_title("Pool balance")
    axs[1].yaxis.set_major_formatter(PCT); axs[1].set_title("Cumulative net loss, % of Dec-2011 pool")
    for ax in axs:
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %y"))
    axs[1].legend(fontsize=8)
    f.tight_layout(); f.savefig(fig / "scenarios.png"); plt.close(f)

    # 4. facility: borrowing base and covenant tests
    T = R["facility"]["terms"]
    f, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for n, c in [("Base", S1), ("Downside", S2), ("Severe", S4)]:
        d = pd.read_csv(out / f"facility_{n.lower()}.csv", index_col=0)
        x = _x(d.index)
        axs[0].plot(x, d["dq60_3m"], color=c, label=n)
        axs[1].plot(x, d["nco_3m_ann"], color=c, label=n)
        axs[2].plot(x, d["excess_spread_3m_ann"], color=c, label=n)
    for ax, key, t in [(axs[0], "trig_dq60", "60+ DPD (3-mo avg)"),
                       (axs[1], "trig_nco", "Annualised net loss (3-mo avg)"),
                       (axs[2], "trig_xs", "Excess spread (3-mo avg)")]:
        ax.axhline(T[key], color=CRIT, lw=1, ls="--")
        ax.annotate("trigger", (1, T[key]), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                    textcoords="offset points", ha="right", color=CRIT, fontsize=8)
        ax.yaxis.set_major_formatter(mt.PercentFormatter(1.0, decimals=1)); ax.set_title(t)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %y"))
    axs[0].legend(fontsize=8, loc="upper left")
    f.tight_layout(); f.savefig(fig / "covenants.png"); plt.close(f)

    # 5. Monte Carlo fan on the net loss test
    q = pd.read_csv(out / "mc_nco_fan.csv", index_col=0)
    x = _x(q.index)
    f, ax = plt.subplots(figsize=(7, 3.6))
    ax.fill_between(x, q["p05"], q["p95"], color=S1, alpha=0.18, lw=0, label="5th–95th percentile")
    ax.plot(x, q["p50"], color=S1, label="Median")
    ax.axhline(T["trig_nco"], color=CRIT, lw=1, ls="--")
    ax.annotate("trigger", (1, T["trig_nco"]), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                textcoords="offset points", ha="right", color=CRIT, fontsize=8)
    p = R["monte_carlo"]["p_breach_24m"]["nco"]
    ax.set_title(f"Net loss covenant test, {R['monte_carlo']['paths']:,} paths — P(breach in 24m) = {p:.0%}")
    ax.yaxis.set_major_formatter(mt.PercentFormatter(1.0, decimals=0))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %y"))
    ax.legend(fontsize=8, loc="lower right")
    f.tight_layout(); f.savefig(fig / "monte_carlo_nco.png"); plt.close(f)

    # 6. unit economics by grade and by purpose (non-prime)
    g = pd.read_csv(out / "unit_economics_grade.csv")
    u = pd.read_csv(out / "unit_economics_purpose_nonprime.csv")
    u = u[u["funded"] >= 2e6].sort_values("ncf_per_dollar")
    f, axs = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.4]})
    colors = [INK2 if s in ("A", "B") else S1 for s in g["segment"]]
    axs[0].bar(g["segment"], g["ncf_per_dollar"], color=colors, width=0.6)
    for i, val in enumerate(g["ncf_per_dollar"]):
        axs[0].annotate(f"{val*100:.1f}¢", (i, val), xytext=(0, 3 if val >= 0 else -11),
                        textcoords="offset points", ha="center", fontsize=8, color=INK)
    axs[0].axhline(0, color=INK2, lw=0.8)
    axs[0].set_title("Net cash flow per $1 funded, by grade")
    axs[0].yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v*100:.0f}¢"))
    axs[1].barh(u["segment"].str.replace("_", " "), u["ncf_per_dollar"], color=S1, height=0.6)
    axs[1].axvline(0, color=INK2, lw=0.8)
    axs[1].set_title("Grades C–G: net cash flow per $1, by loan purpose")
    axs[1].xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v*100:.0f}¢"))
    axs[1].grid(axis="y", visible=False)
    f.tight_layout(); f.savefig(fig / "unit_economics.png"); plt.close(f)
