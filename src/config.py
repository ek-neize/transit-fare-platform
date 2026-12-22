"""One place for every setting, so nothing is hard-coded elsewhere."""
import os
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"                       # what an agency would send us
DB = DATA / "transit.duckdb"             # the warehouse
EXPORTS = ROOT / "powerbi" / "exports"   # small CSVs Power BI reads
RESULTS = ROOT / "results"               # metrics written by each stage
MLFLOW_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"

SEED = 42
START, END = "2024-12-02", "2026-11-29"  # two years: one to learn seasons, one to test on
N_CARDS = 11_000

# In real life this secret lives in a vault, never in code.
HASH_SALT = os.environ.get("CARD_HASH_SALT", "demo-only-salt")

# Fictional agencies, shaped like a big-city, a regional-rail and a suburban operator.
AGENCIES = {
    "METRO":  dict(name="Metro City Transit", base_fare=3.30, share=0.55, monthly_cap=47),
    "RAIL":   dict(name="Regional Rail",      base_fare=7.50, share=0.25, monthly_cap=None),
    "SUBURB": dict(name="Suburban Bus",       base_fare=3.80, share=0.20, monthly_cap=None),
}
ROUTES = {  # route_id: (agency, mode, share of the agency's riders, fare multiplier)
    "M1": ("METRO", "subway", .34, 1), "M2": ("METRO", "subway", .28, 1),
    "M3": ("METRO", "streetcar", .16, 1), "M4": ("METRO", "bus", .12, 1),
    "M5": ("METRO", "bus", .10, 1),
    "R1": ("RAIL", "rail", .40, 1.0), "R2": ("RAIL", "rail", .30, 1.2),
    "R3": ("RAIL", "rail", .18, .8), "R4": ("RAIL", "rail", .12, 1.4),
    "S1": ("SUBURB", "bus", .38, 1), "S2": ("SUBURB", "bus", .27, 1),
    "S3": ("SUBURB", "bus", .20, 1), "S4": ("SUBURB", "bus", .15, 1),
}
# Fare rises happen on DIFFERENT dates. That staggering is what lets us
# separate the effect of price from the effect of season (Stage 4).
FARE_CHANGES = {"RAIL": ("2025-05-01", .06), "METRO": ("2025-10-01", .08), "SUBURB": ("2026-03-01", .10)}

SEGMENTS = {  # share, fare discount product, TRUE elasticities used by the simulator
    "commuter":   dict(share=.45, product="ADULT",  price_mult=1.00, fare_el=-.15, service_el=.45),
    "student":    dict(share=.22, product="YOUTH",  price_mult=.75,  fare_el=-.30, service_el=.55),
    "senior":     dict(share=.13, product="SENIOR", price_mult=.65,  fare_el=-.25, service_el=.65),
    "occasional": dict(share=.20, product="ADULT",  price_mult=1.00, fare_el=-.50, service_el=.80),
}
HOLIDAYS = [
    "2024-12-25", "2024-12-26", "2025-01-01", "2025-02-17", "2025-04-18", "2025-05-19", "2025-07-01",
    "2025-08-04", "2025-09-01", "2025-10-13", "2025-12-25", "2025-12-26", "2026-01-01", "2026-02-16",
    "2026-04-03", "2026-05-18", "2026-07-01", "2026-08-03", "2026-09-07", "2026-10-12",
]
