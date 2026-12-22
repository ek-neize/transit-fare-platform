import shutil
import tempfile
from pathlib import Path

import duckdb
import pandas as pd

from src import config, warehouse

# work on copies, so the real data stays safe
tmp = Path(tempfile.mkdtemp())
shutil.copy(config.DB, tmp / "copy.duckdb")

taps = pd.read_parquet(config.RAW / "taps_2026-03.parquet")
taps.loc[taps.index[::10], "route_id"] = "NEW_CODE"   # every 10th tap gets a route we don't know
taps.to_parquet(tmp / "taps_2026-03.parquet")

config.RAW = tmp
con = duckdb.connect(str(tmp / "copy.duckdb"))
revenue = "SELECT sum(fare_paid) FROM fact_fare_transactions WHERE date BETWEEN '2026-03-01' AND '2026-03-31'"

print("March revenue before:", con.execute(revenue).fetchone()[0])
try:
    warehouse.load_month(con, "2026-03")
except warehouse.QualityGateError as error:
    print("STOPPED:", error)
print("March revenue after: ", con.execute(revenue).fetchone()[0])

warehouse.MAX_QUARANTINE_RATE = 1.0                   # now switch the gate off
warehouse.load_month(con, "2026-03")
print("With the gate off:   ", con.execute(revenue).fetchone()[0])
con.close()
shutil.rmtree(tmp)