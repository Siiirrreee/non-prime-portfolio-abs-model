-- Unit economics by segment, per $1 originated.
-- Inputs: loans (one row per loan), loan_months (reconstructed monthly panel).
-- Parameters are filled in by npf/economics.py: {cof}, {adv}, {serv}, {segment}
WITH bal AS (
    SELECT loan_idx, SUM(bal_start) / 12.0 AS balance_years
    FROM loan_months
    GROUP BY loan_idx
),
loan_level AS (
    SELECT
        l.*,
        b.balance_years,
        l.total_rec_int + l.total_rec_late_fee                    AS interest_fees,
        {cof} * {adv} * b.balance_years                           AS funding_cost,
        {serv} * b.balance_years                                  AS servicing_cost
    FROM loans l
    JOIN bal b USING (loan_idx)
)
SELECT
    {segment}                                                     AS segment,
    COUNT(*)                                                      AS loans,
    SUM(funded_amnt)                                              AS funded,
    AVG(int_rate)                                                 AS avg_rate,
    AVG(charged_off)                                              AS default_rate,
    SUM(interest_fees) / SUM(funded_amnt)                         AS interest_per_dollar,
    SUM(principal_loss) / SUM(funded_amnt)                        AS gross_loss_per_dollar,
    SUM(net_recovery) / SUM(funded_amnt)                          AS recovery_per_dollar,
    SUM(funding_cost) / SUM(funded_amnt)                          AS funding_cost_per_dollar,
    SUM(servicing_cost) / SUM(funded_amnt)                        AS servicing_per_dollar,
    SUM(interest_fees - principal_loss + net_recovery - funding_cost - servicing_cost)
        / SUM(funded_amnt)                                        AS ncf_per_dollar,
    SUM(interest_fees - principal_loss + net_recovery - funding_cost - servicing_cost)
        / SUM(balance_years)                                      AS ncf_return_on_avg_balance
FROM loan_level
GROUP BY 1
ORDER BY 1;
