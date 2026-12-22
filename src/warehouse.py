"""STAGE 2 - Check raw data, hide card numbers, load the star schema, build marts.

Run:  python -m src.warehouse            (all months)
      python -m src.warehouse 2026-03    (re-load one month; safe to repeat)
"""
import sys
import duckdb
import pandas as pd
import pandera.pandas as pa
from src import config as c

MAX_QUARANTINE_RATE = 0.02   # more than 2% bad rows = stop, something upstream broke


class QualityGateError(Exception):
    pass


def load_dimensions(con):
    con.execute((c.ROOT / "sql/01_schema.sql").read_text())
    agencies = pd.DataFrame([dict(agency_id=k, agency_name=v["name"], base_fare=v["base_fare"],
                                  monthly_cap=v["monthly_cap"]) for k, v in c.AGENCIES.items()])
    routes = pd.DataFrame([dict(route_id=k, agency_id=v[0], mode=v[1], fare_multiplier=v[3]) for k, v in c.ROUTES.items()])
    products = pd.DataFrame([("ADULT", "Adult pay-as-you-go"), ("YOUTH", "Youth / student"), ("SENIOR", "Senior")],
                            columns=["fare_product", "product_name"])
    for name, df in [("dim_transit_agency", agencies), ("dim_route", routes), ("dim_fare_product", products)]:
        con.register("tmp", df); con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM tmp"); con.unregister("tmp")
    con.execute(f"""CREATE OR REPLACE TABLE dim_service_change AS SELECT * FROM read_csv('{c.RAW}/service_changes.csv')""")
    # PRIVACY: the real card number stops here. Only a salted one-way hash goes further.
    con.execute(f"""CREATE OR REPLACE TABLE dim_card AS
        SELECT sha256(? || card_number) AS card_key, segment, home_agency, home_route
        FROM read_parquet('{c.RAW}/cards.parquet')""", [c.HASH_SALT])
    holidays = ",".join(f"DATE '{h}'" for h in c.HOLIDAYS)
    con.execute(f"""CREATE OR REPLACE TABLE dim_date AS SELECT date, year(date) AS year, month(date) AS month,
        dayofyear(date) AS day_of_year, isodow(date) AS day_of_week, isodow(date) >= 6 AS is_weekend,
        date IN ({holidays}) AS is_holiday, temp_c, rain, snow FROM read_csv('{c.RAW}/weather.csv')""")


def load_month(con, month):
    """Validate one month. Good rows go to the fact table, bad rows to quarantine with a reason."""
    con.execute(f"""CREATE OR REPLACE TEMP TABLE checked AS
        SELECT t.*, tap_ts::DATE AS date, CASE
            WHEN card_number IS NULL THEN 'missing_card'
            WHEN r.route_id IS NULL THEN 'unknown_route'
            WHEN fare_paid < 0 OR fare_paid > 50 THEN 'fare_out_of_range'
            WHEN strftime(tap_ts, '%Y-%m') <> '{month}' THEN 'wrong_month'
            WHEN row_number() OVER (PARTITION BY tap_id ORDER BY tap_ts) > 1 THEN 'duplicate_tap'
            END AS reason
        FROM read_parquet('{c.RAW}/taps_{month}.parquet') t LEFT JOIN dim_route r USING (route_id)""")
    raw, bad = con.execute("SELECT count(*), count(reason) FROM checked").fetchone()
    rate = bad / raw if raw else 1.0
    ok = raw > 0 and rate <= MAX_QUARANTINE_RATE
    con.execute("DELETE FROM quality_log WHERE batch_month = ?", [month])
    con.execute("INSERT INTO quality_log VALUES (?,?,?,?,?,?,now()::TIMESTAMP)",
                [month, raw, raw - bad if ok else 0, bad, rate, "PASS" if ok else "FAIL"])
    if not ok:
        raise QualityGateError(f"{month}: {rate:.1%} bad rows is above the {MAX_QUARANTINE_RATE:.0%} limit")
    # delete-then-insert inside a transaction makes re-runs safe (idempotent)
    con.execute("BEGIN")
    for t in ("fact_fare_transactions", "quarantine_taps"):
        con.execute(f"DELETE FROM {t} WHERE strftime(date, '%Y-%m') = ?", [month])
    con.execute("""INSERT INTO fact_fare_transactions SELECT tap_id, tap_ts, date, sha256(? || card_number), agency_id,
        route_id, fare_product, discount_type, gross_fare, fare_paid FROM checked WHERE reason IS NULL""", [c.HASH_SALT])
    con.execute("INSERT INTO quarantine_taps SELECT tap_id, tap_ts, date, route_id, fare_paid, reason FROM checked WHERE reason IS NOT NULL")
    con.execute("COMMIT")
    return raw, bad


ROUTE_DAY_CONTRACT = pa.DataFrameSchema({   # a "data contract": what models may rely on
    "date": pa.Column("datetime64[us]", coerce=True),
    "route_id": pa.Column(str, pa.Check.isin(list(c.ROUTES))),
    "taps": pa.Column(int, pa.Check.gt(0)),
    "revenue": pa.Column(float, pa.Check.ge(0)),
    "service_reduction": pa.Column(float, pa.Check.in_range(0, 1)),
}, unique=["date", "route_id"])


def build_marts(con):
    con.execute((c.ROOT / "sql/02_marts.sql").read_text())
    ROUTE_DAY_CONTRACT.validate(con.execute("SELECT * FROM mart_route_day").df(), lazy=True)
    gap = con.execute("""SELECT max(abs(gross_fare_value - collected_from_riders - transfer_reimbursement
        - fare_cap_discount)) FROM mart_settlement""").fetchone()[0]
    if gap > 0.01:
        raise QualityGateError(f"settlement does not reconcile: off by ${gap}")


def main(months=None):
    con = duckdb.connect(str(c.DB))
    load_dimensions(con)
    months = months or sorted(p.stem[5:] for p in c.RAW.glob("taps_*.parquet"))
    raw = bad = 0
    for m in months:
        r, b = load_month(con, m); raw += r; bad += b
    build_marts(con)
    print(f"loaded {raw - bad:,} taps, quarantined {bad:,} ({bad / raw:.2%}); settlement reconciles")
    print(con.execute("SELECT reason, count(*) n FROM quarantine_taps GROUP BY 1 ORDER BY 2 DESC").df().to_string(index=False))
    con.close()


if __name__ == "__main__":
    main(sys.argv[1:] or None)
