
-- Query 1: Revenue by plan from successful recharges
SELECT
    p.plan_id,
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr
FROM recharges r
JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
JOIN plans p
    ON s.plan_id = p.plan_id
WHERE LOWER(r.status) = 'success'
GROUP BY p.plan_id, p.plan_name
ORDER BY total_revenue_inr DESC;


-- Query 2: Subscribers who have never had a successful recharge
SELECT
    s.subscriber_id,
    s.city
FROM subscribers s
WHERE NOT EXISTS (
    SELECT 1
    FROM recharges r
    WHERE r.subscriber_id = s.subscriber_id
      AND LOWER(r.status) = 'success'
)
ORDER BY s.subscriber_id;


-- Query 3: Rank subscribers by successful recharge revenue within each city
SELECT
    s.subscriber_id,
    s.city,
    COALESCE(SUM(
        CASE
            WHEN LOWER(r.status) = 'success'
            THEN r.amount_inr
            ELSE 0
        END
    ), 0) AS successful_recharge_revenue_inr,
    RANK() OVER (
        PARTITION BY s.city
        ORDER BY COALESCE(SUM(
            CASE
                WHEN LOWER(r.status) = 'success'
                THEN r.amount_inr
                ELSE 0
            END
        ), 0) DESC
    ) AS city_revenue_rank
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
GROUP BY s.subscriber_id, s.city
ORDER BY s.city, city_revenue_rank;


-- Query 4: Running successful recharge total for subscriber TP00010
SELECT
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND LOWER(status) = 'success'
ORDER BY recharge_date, recharge_id;
