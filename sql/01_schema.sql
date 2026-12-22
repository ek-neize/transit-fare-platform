-- STAR SCHEMA: one big table of events (fact) surrounded by small lookup tables (dimensions).
-- Grain of the fact table: ONE ROW = ONE ACCEPTED TAP.
CREATE TABLE IF NOT EXISTS fact_fare_transactions (
    tap_id BIGINT, tap_ts TIMESTAMP, date DATE, card_key VARCHAR,   -- card_key is a salted hash
    agency_id VARCHAR, route_id VARCHAR, fare_product VARCHAR, discount_type VARCHAR,
    gross_fare DECIMAL(8,2), fare_paid DECIMAL(8,2));
CREATE TABLE IF NOT EXISTS quarantine_taps (tap_id BIGINT, tap_ts TIMESTAMP, date DATE, route_id VARCHAR,
    fare_paid DOUBLE, reason VARCHAR);
CREATE TABLE IF NOT EXISTS quality_log (batch_month VARCHAR, raw_rows BIGINT, loaded_rows BIGINT,
    quarantined_rows BIGINT, quarantine_rate DOUBLE, status VARCHAR, checked_at TIMESTAMP);
