# Memo: Non-Prime Consumer Pool, Forecast and Warehouse Facility Review

**To:** Warehouse lender credit committee (illustrative)
**From:** Jeremiah J. Johnson
**Pool:** Lending Club grades C–G, open book at Dec-2011: 14,442 loans, $152.7M

## Bottom line

The pool supports an **$118.8M borrowing base** and passes every covenant in the base case. However, **excess spread is the binding constraint**: a 1.5× rise in defaults breaches it within seven months. I recommend tighter eligibility and a reserve account before closing, not a lower advance rate.

## 1. Forecast credibility

- The roll-rate model was fit on data through Dec-2011 and tested on 2012. **The net charge-off forecast was 5.9% below actual** (monthly MAPE 8.6%), with interest at +2.0% and ending balance at +3.5%.
- Over 24 months, actual cumulative net loss was **11.5% of the pool** vs a **9.8% base case**: the base under-called second-year losses. Size reserves off the downside case (13.7%), not the base.
- The model under-forecast prepayments by 19%. Faster prepayment shrinks the pool sooner, which lowers dollar exposure but also cuts excess spread.

## 2. Facility and covenants

| Test (3-mo avg) | Trigger | Base peak/trough | Downside | Severe |
|---|---|---|---|---|
| 60+ DPD | ≤ 2.0% | 1.50% | breach Aug-2012 | breach May-2012 |
| Annualised net loss | ≤ 12% | 9.1% | breach Oct-2012 | breach Jul-2012 |
| Excess spread | ≥ 0% | 1.1% | breach Jul-2012 | breach Jun-2012 |

- **Concentration:** 60-month loans are 67% of eligible receivables against a 60% cap, producing a $10.8M haircut. Grades F–G are 13.1%, inside their 15% cap.
- **Monte Carlo** (10,000 paths): the chance of any covenant breach is **29% within 12 months and 47% within 24**, almost all of it from excess spread. The net-loss trigger alone has a 20% chance of breaching within 24 months.
- **Liquidity:** required paydowns exceed principal collections by up to $0.49M in some base-case months.

## 3. Where the money is made and lost (grades C–G, per $1 funded)

- The portfolio earns **1.2¢ net cash flow per $1** after a 6.5% cost of funds and 1.5% servicing, which is thin.
- **Small-business loans lose 8.5¢** ($14.5M funded, 7% of the book). Medical loans (−2.7¢) and "other" loans (−1.4¢) also lose money.
- Car (5.5¢), wedding (4.5¢) and credit-card refinance (4.4¢) loans earn the most. Debt consolidation, 57% of the book, earns 1.6¢.

## Recommendations

1. **Exclude small-business loans from eligibility**, or cap them at 3%. This removes the worst-performing segment without cutting the advance rate.
2. **Add a cash reserve that builds when 3-month excess spread falls below 1.5%**, ahead of the 0% trigger. In the base case excess spread bottoms at 1.1%, so the reserve would start filling before a breach.
3. **Use downside losses (about 14% cumulative) for credit enhancement sizing.** The base case under-called actual losses by about 15% over 24 months.
4. **Model the next step:** add prepayment seasonality and a rate driver, and widen the stress volatility. Actual losses sat near the 95th percentile of the Monte Carlo, which means the stress is too narrow.

*Data: public Lending Club 2007–2011 loan file. Facility terms and funding costs are illustrative. Code and outputs: this repository.*
