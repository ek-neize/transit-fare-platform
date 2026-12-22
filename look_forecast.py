import pandas as pd

test = pd.read_parquet("data/forecast_test.parquet")
test["day"] = test.date.dt.day_name()
models = ["seasonal_naive", "four_week_avg", "holt_winters", "lightgbm"]


def wape(actual, forecast):
    total_miss = (actual - forecast).abs().sum()
    return total_miss / actual.sum() * 100


two_weeks = test[(test.route_id == "M1") & test.date.between("2026-10-12", "2026-10-25")]
print("Route M1, two weeks in October")
print(two_weeks[["date", "day", "taps", "seasonal_naive", "lightgbm"]].to_string(index=False, float_format="%.0f"))
print(f"\nSame as last week: {wape(two_weeks.taps, two_weeks.seasonal_naive):.1f}% error")
print(f"LightGBM:          {wape(two_weeks.taps, two_weeks.lightgbm):.1f}% error")

print("\nAll 13 routes, all 17 test weeks")
for model in models:
    print(f"{model:15} {wape(test.taps, test[model]):5.1f}%")