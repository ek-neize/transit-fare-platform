import pandas as pd

taps = pd.read_parquet("data/raw/taps_2026-03.parquet")

print("Rows and columns:", taps.shape)
print(taps.head(3).T)

print("\nTaps by weekday (0 = Monday)")
print(taps.groupby(taps.tap_ts.dt.day_of_week).size())

print("\nTaps by hour")
print(taps.groupby(taps.tap_ts.dt.hour).size())

print("\nBroken rows")
print("missing card: ", taps.card_number.isna().sum())
print("unknown route:", (taps.route_id == "??").sum())
print("\nAverage taps per day, by weekday")
daily = taps.groupby(taps.tap_ts.dt.date).size()
daily.index = pd.to_datetime(daily.index)
print(daily.groupby(daily.index.day_of_week).mean().round(0))
