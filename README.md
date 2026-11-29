# Non-Prime Consumer Portfolio Forecasting & ABS Funding Model

A small, end-to-end version of a strategic finance team's work at a non-prime consumer lender:

1. **Forecasting & Financial Planning**: vintage loss curves, a roll-rate (Markov) model of delinquency, charge-offs and prepayments, a 12-month backtest against actuals, and base / downside / severe scenarios.
2. **Capital Markets**: a warehouse facility borrowing base (eligibility, advance rate, concentration limits), monthly covenant tests, and a 10,000-path Monte Carlo of covenant headroom.
3. **Business & Portfolio Analytics**: unit economics and net cash flow per $1 originated by grade, term and loan purpose, written in DuckDB SQL and checked against pandas.

**Data:** the public Lending Club 2007–2011 loan file (39,786 standard-policy loans). Grades C–G are the non-prime book: **17,666 loans, $220.5M funded, 20.6% lifetime default rate.**

---

## Headline results

| | Result |
|---|---|
| **Backtest (2012, forecast using data through Dec-2011)** | Net charge-offs **$8.80M forecast vs $9.36M actual (−5.9%)**, monthly MAPE 8.6%. Interest **+2.0%**. Ending balance **+3.5%**. Prepayments **−19%**: the main miss. |
| **24-month scenarios** (cum. net loss, % of Dec-2011 pool) | Base **9.8%** · Downside **13.7%** · Severe **17.4%** · Actual **11.5%**. Actual landed between base and downside. |
| **Borrowing base** (Dec-2011) | $150.6M eligible → **$118.8M borrowing base** at 85%. 60-month loans are 67% of eligible vs a 60% cap, a **$10.8M concentration haircut**. |
| **Covenants** | Base: no breach. Peak 60+ DPD 1.50% vs 2.0% trigger; peak net loss 9.1% vs 12%; min excess spread 1.1% vs 0%. Downside: first breach **Jul-2012** (excess spread). Severe: **May-2012**. |
| **Monte Carlo** (10,000 paths) | P(any covenant breach) **29% within 12 months, 47% within 24**, driven by excess spread. Net-loss trigger alone: 6% / 20%. Antithetic pairs cut the estimator's variance **1.9×**. |
| **Unit economics** (6.5% cost of funds on an 85% advance, 1.5% servicing) | Grades C–G earn **1.2¢ net cash flow per $1 funded**. Grade A loses 2.6¢ and G earns 3.7¢. **Small-business loans lose 8.5¢ per $1** on $14.5M funded; car and credit-card refinance loans earn 4–5.5¢. |

## 1. Forecasting & Financial Planning

![Vintage curves](figures/vintage_curves.png)

The 2007–08 and 2011 vintages finish near **14–15%** cumulative net loss. The 2009–10 vintages, underwritten after the crisis, finish near **10–11%**.

**Roll-rate model.** The public file has one row per loan, so `src/npf/panel.py` rebuilds a **553,240-row monthly panel** from issue and last-payment dates:

- A loan is current until its last payment, then rolls one bucket a month (1–30 → 31–60 → 61–90 → 91–120 DPD) and charges off at about 150 DPD, as Lending Club did.
- Default-onset and prepayment hazards are estimated by **grade × term × months-on-book**, dollar-weighted. Thin cells fall back to grade × months-on-book, then to grade.
- One-month transitions from current: 98.6% stay current, **0.54% roll to 30 DPD**, 0.85% prepay ([matrix](outputs/roll_rate_matrix.csv)).

**Backtest.** The model is fit only on data through Dec-2011, then forecasts the open book (14,442 loans, $152.7M) through 2012:

![Backtest](figures/backtest_2012.png)

Charge-offs track closely for the first half of the year; from July the model runs below actual. Prepayments are under-forecast. The model has no seasonality or rate-refinance driver, which is the likely cause and the next thing to add.

**Scenarios.** Base, downside (default hazard ×1.5, prepay ×0.85) and severe (×2.0, ×0.70):

![Scenarios](figures/scenarios.png)

## 2. Capital Markets: warehouse facility

Terms are illustrative (`src/npf/facility.py`):

- **Eligible:** current and 1–30 DPD receivables
- **Concentration caps:** grades F–G ≤ 15%, 60-month loans ≤ 60%
- **Advance rate:** 85%, amortising with the borrowing base
- **Costs:** 6.5% all-in cost of funds, 1.5% servicing
- **Triggers (3-month averages):** 60+ DPD ≤ 2.0%, annualised net loss ≤ 12%, excess spread ≥ 0%. The delinquency and loss triggers sit about 30% above the base-case peak.

![Covenants](figures/covenants.png)

Monthly borrowing base, advance, required paydown and test results for each scenario are in `outputs/facility_*.csv`.

One finding: in some base-case months the required paydown exceeds principal collections by up to **$0.49M**. That gap has to come from excess spread or equity, so it is worth tracking in a liquidity forecast.

**Monte Carlo stress.** Credit conditions follow an AR(1) multiplier on default hazards (φ = 0.85, σ = 0.12 a month), with prepayments moving the other way. It uses antithetic variates, the variance-reduction approach from [monte-carlo-financial-simulation](https://github.com/Siiirrreee/monte-carlo-financial-simulation).

![Monte Carlo](figures/monte_carlo_nco.png)

The 24-month net loss distribution has a median of 9.7%, a 95th percentile of 11.7% and a 99th of 12.6%. The actual outcome, 11.5%, sat near the 95th percentile. That suggests σ is too low for a stress model, and the honest takeaway is to widen it.

## 3. Business & Portfolio Analytics

![Unit economics](figures/unit_economics.png)

Net cash flow per $1 = interest and fees − principal loss + net recoveries − funding cost − servicing, over each loan's actual life. The logic is written once in SQL (`sql/unit_economics.sql`, run in DuckDB) and once in pandas. The two match to 1.8e-16.

- Higher grades earn more net of losses because the rate premium outruns the extra defaults: G defaults 32% of the time yet earns 3.7¢.
- At a 6.5% cost of funds, **grades A–B are negative, and so are 36-month loans across all grades**. This 2007–2011 book was priced for near-zero rates.
- Loan purpose stands in for merchant or product mix. **Small business (−8.5¢), medical (−2.7¢) and "other" (−1.4¢)** destroy value; debt consolidation, 57% of the book, earns 1.6¢.

The CSVs in `outputs/` are shaped as Tableau extracts: vintage curves, backtest, scenarios, facility tests and unit economics.

## Lender memo

[`docs/lender_memo.md`](docs/lender_memo.md) gives the findings and recommendations in two pages.

## Run it

```bash
pip install -r requirements.txt
python run_all.py        # downloads the data (SHA-256 checked), writes outputs/ and figures/ in ~10s
pytest -q                # 9 unit tests on synthetic books; also run by GitHub Actions
```

```
src/npf/
  data.py        load, checksum, clean
  panel.py       monthly panel reconstruction, scheduled amortization
  rollrate.py    hazard estimation, cohort roll-rate engine (vectorised across paths)
  facility.py    borrowing base, concentration limits, covenant tests
  montecarlo.py  AR(1) credit multiplier, antithetic paths
  economics.py   DuckDB unit economics + vintage curves, pandas cross-check
  charts.py
sql/             unit_economics.sql, vintage_curves.sql
```

## Limitations

- **No payment history.** Delinquency buckets are rebuilt from last-payment dates, so cures cannot be observed. Balances follow the scheduled amortization, so partial prepayments are ignored.
- **Runoff only.** Lending Club stopped issuing into this file after Dec-2011, so the facility is modelled as an amortising pool with no new draws.
- **Illustrative terms.** Facility terms and the 6.5% cost of funds are not from a real deal. Recovery and loss-severity ratios are fit on pre-2012 charge-offs, which uses their lifetime recoveries.
- **A proxy for lease-to-own.** Lending Club personal loans stand in for a non-prime point-of-sale or lease-to-own book. The mechanics carry over; the loss levels do not.
