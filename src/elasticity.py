"""STAGE 4b - How much does ridership move when price or service moves? (regression)

Agencies raised fares on different dates. In the 8 weeks either side of each rise we compare
the agency that changed with those that did not (difference-in-differences).
Because WE built the data, we know the true answer and can check the method recovers it.
Run:  python -m src.elasticity
"""
import json
import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from src import config as c

SQL = """
WITH seen AS (SELECT card_key, min(date) a, max(date) b FROM fact_fare_transactions GROUP BY 1),
active AS (  -- cards 'alive' on each day, so churn is not mistaken for price sensitivity
  SELECT d.date, k.home_route AS route_id, k.segment, count(*) AS cards
  FROM dim_date d JOIN seen s ON d.date BETWEEN s.a AND s.b JOIN dim_card k USING (card_key) GROUP BY ALL),
taps AS (
  SELECT f.date, k.home_route AS route_id, k.segment, count(*) AS taps
  FROM fact_fare_transactions f JOIN dim_card k USING (card_key) WHERE discount_type <> 'transfer' GROUP BY ALL)
SELECT a.*, coalesce(t.taps, 0) AS taps, m.agency_id, m.service_reduction
FROM active a LEFT JOIN taps t USING (date, route_id, segment) JOIN mart_route_day m USING (date, route_id)"""


def two_way_demean(df, cols, unit, time, w):
    """Remove everything constant per route and everything shared by a day (season, weather, holidays)."""
    x = df[cols].astype(float).copy()
    for _ in range(60):
        for key in (unit, time):
            x -= x.mul(w, axis=0).groupby(key).transform("sum").div(w.groupby(key).transform("sum"), axis=0)
    return x


def estimate(panel):
    rows = []
    for seg, p in panel.groupby("segment"):
        stacks = []
        for ag, (day, _) in c.FARE_CHANGES.items():
            day = pd.Timestamp(day)
            s = p[(p.date >= day - pd.Timedelta(days=56)) & (p.date < day + pd.Timedelta(days=56))].copy()
            s["ln_fare"] = np.where((s.agency_id == ag) & (s.date >= day), np.log(1 + c.FARE_CHANGES[ag][1]), 0.0)
            s["unit"], s["time"] = ag + s.route_id, ag + s.date.astype(str)
            stacks.append(s)
        d = pd.concat(stacks, ignore_index=True)
        d = d[d.taps > 0].reset_index(drop=True)
        d["y"] = np.log(d.taps / d.cards)
        w = d.taps.groupby(d.unit).transform("mean")
        x = two_way_demean(d, ["y", "ln_fare", "service_reduction"], d.unit, d.time, w)
        fit = sm.WLS(x.y, x[["ln_fare", "service_reduction"]], weights=w).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(d.unit)[0]})
        ci = fit.conf_int()
        rows.append(dict(segment=seg, fare_elasticity=fit.params["ln_fare"], fare_low=ci.loc["ln_fare", 0], fare_high=ci.loc["ln_fare", 1],
                         true_fare_elasticity=c.SEGMENTS[seg]["fare_el"], service_coef=fit.params["service_reduction"],
                         service_low=ci.loc["service_reduction", 0], service_high=ci.loc["service_reduction", 1]))
    return pd.DataFrame(rows)


def main():
    con = duckdb.connect(str(c.DB), read_only=True); panel = con.execute(SQL).df(); con.close()
    est = estimate(panel).round(3)
    c.RESULTS.mkdir(exist_ok=True); c.EXPORTS.mkdir(parents=True, exist_ok=True)
    (c.RESULTS / "elasticity.json").write_text(json.dumps(est.to_dict("records"), indent=2))
    est.to_csv(c.EXPORTS / "elasticity.csv", index=False)
    print(est.to_string(index=False))


if __name__ == "__main__":
    main()
