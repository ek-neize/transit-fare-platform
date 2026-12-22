"""STAGE 6 - The what-if maths, kept apart from the screen so it can be tested."""
import json
import duckdb
import numpy as np
import pandas as pd
from src import config as c


def baseline():
    """A typical week today: average of the last 4 full weeks, by agency and rider segment."""
    con = duckdb.connect(str(c.DB), read_only=True)
    df = con.execute("""SELECT f.agency_id, k.segment, count(*) / 4.0 AS taps, sum(f.fare_paid)::DOUBLE / 4 AS revenue
        FROM fact_fare_transactions f JOIN dim_card k USING (card_key)
        WHERE f.date > (SELECT max(date) FROM dim_date) - 28 GROUP BY ALL ORDER BY ALL""").df()
    con.close(); return df


def load_elasticity():
    return pd.DataFrame(json.loads((c.RESULTS / "elasticity.json").read_text()))


def simulate(base, el, fare_change=0.0, service_cut=0.0):
    """fare_change .05 = +5%; service_cut .10 = 10% less service. Returns low / expected / high."""
    d = base.merge(el, on="segment")
    for name, fe, sv in [("low", "fare_low", "service_low"), ("expected", "fare_elasticity", "service_coef"),
                         ("high", "fare_high", "service_high")]:
        # for a fare CUT, the more negative elasticity is the better case for ridership, so swap the ends
        if fare_change < 0 and name != "expected":
            fe = "fare_high" if name == "low" else "fare_low"
        k = (1 + fare_change) ** d[fe] * np.exp(d[sv] * service_cut)
        d[f"taps_{name}"] = d.taps * k
        d[f"revenue_{name}"] = d.revenue * k * (1 + fare_change)
    return d
