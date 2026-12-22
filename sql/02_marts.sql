-- MARTS: small, ready-to-use summaries built from the star schema.
CREATE OR REPLACE TABLE mart_route_day AS
WITH taps AS (
    SELECT date, route_id, count(*) AS taps, sum(fare_paid) AS revenue, count(DISTINCT card_key) AS riders
    FROM fact_fare_transactions GROUP BY ALL),
service AS (
    SELECT d.date, s.route_id, max(s.service_reduction) AS reduction,
           max(CASE WHEN s.is_planned THEN s.service_reduction ELSE 0 END) AS planned_reduction,
           max(s.change_type) AS change_type
    FROM dim_date d JOIN dim_service_change s ON d.date BETWEEN s.start_date AND s.end_date GROUP BY ALL)
SELECT d.date, r.agency_id, r.route_id, r.mode, d.day_of_week, d.month, d.day_of_year, d.is_weekend, d.is_holiday,
       d.temp_c, d.rain, d.snow, coalesce(t.taps, 0) AS taps, coalesce(t.revenue, 0)::DOUBLE AS revenue,
       coalesce(t.riders, 0) AS riders, coalesce(s.reduction, 0) AS service_reduction,
       coalesce(s.planned_reduction, 0) AS planned_reduction, coalesce(s.change_type, 'normal') AS service_status
FROM dim_date d CROSS JOIN dim_route r
LEFT JOIN taps t USING (date, route_id) LEFT JOIN service s USING (date, route_id)
ORDER BY route_id, date;

-- Who is owed what. Riders pay for the first leg only; the second agency's
-- forgone fare is reimbursed by a (simulated) regional transfer program.
CREATE OR REPLACE TABLE mart_settlement AS
SELECT date_trunc('month', date)::DATE AS month, agency_id, count(*) AS taps, sum(gross_fare) AS gross_fare_value,
       sum(fare_paid) AS collected_from_riders,
       sum(CASE WHEN discount_type = 'transfer' THEN gross_fare ELSE 0 END) AS transfer_reimbursement,
       sum(CASE WHEN discount_type = 'fare_cap' THEN gross_fare ELSE 0 END) AS fare_cap_discount,
       round(sum(fare_paid) * 0.04, 2) AS processing_fee,            -- 4% is an illustrative rate
       sum(fare_paid) + sum(CASE WHEN discount_type = 'transfer' THEN gross_fare ELSE 0 END)
           - round(sum(fare_paid) * 0.04, 2) AS net_settlement
FROM fact_fare_transactions GROUP BY ALL ORDER BY 1, 2;

CREATE OR REPLACE TABLE mart_card_usage AS
SELECT date_trunc('month', f.date)::DATE AS month, f.agency_id, f.fare_product, c.segment,
       count(*) AS taps, count(DISTINCT f.card_key) AS active_cards, sum(f.fare_paid) AS revenue,
       count(DISTINCT CASE WHEN f.discount_type = 'fare_cap' THEN f.card_key END) AS capped_cards
FROM fact_fare_transactions f JOIN dim_card c USING (card_key) GROUP BY ALL ORDER BY ALL;
