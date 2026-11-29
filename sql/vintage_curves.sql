-- Cumulative net loss rate by origination vintage (year) and months on book.
WITH v AS (
    SELECT
        l.loan_idx,
        l.funded_amnt,
        CAST(FLOOR(l.issue_m / 12) AS INTEGER) AS vintage,
        m.k                                    AS mob,
        m.gross_co - m.recovery                AS net_loss
    FROM loans l
    JOIN loan_months m USING (loan_idx)
),
funded AS (
    SELECT CAST(FLOOR(issue_m / 12) AS INTEGER) AS vintage, SUM(funded_amnt) AS funded
    FROM loans GROUP BY 1
),
by_mob AS (
    SELECT vintage, mob, SUM(net_loss) AS net_loss FROM v GROUP BY 1, 2
)
SELECT
    b.vintage,
    b.mob,
    SUM(b.net_loss) OVER (PARTITION BY b.vintage ORDER BY b.mob) / f.funded AS cum_net_loss_rate
FROM by_mob b
JOIN funded f USING (vintage)
ORDER BY 1, 2;
