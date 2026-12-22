"""STAGE 6 - Write small, tidy CSVs for Power BI. No card-level rows leave the warehouse."""
import duckdb
import pandas as pd
from src import config as c
from src.scenario import baseline


def main():
    c.EXPORTS.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(c.DB), read_only=True)
    for t in ("dim_date", "dim_transit_agency", "dim_route", "dim_fare_product", "dim_service_change",
              "mart_route_day", "mart_settlement", "mart_card_usage"):
        con.execute(f"SELECT * FROM {t}").df().to_csv(c.EXPORTS / f"{t}.csv", index=False)
    con.close()
    pd.read_parquet(c.DATA / "forecast_test.parquet").round(1).to_csv(c.EXPORTS / "forecast_test.csv", index=False)
    baseline().round(2).to_csv(c.EXPORTS / "scenario_baseline.csv", index=False)
    print("exported", len(list(c.EXPORTS.glob("*.csv"))), "files to powerbi/exports")


if __name__ == "__main__":
    main()
