import numpy as np

from src import forecast

data = forecast.add_features(forecast.load_panel())
for column in ["rain", "snow"]:
    data[column] = data[column].astype(int)
data["riders_that_day"] = data.riders / data.mean4     # only known AFTER the day is over

forecast.holt_winters = lambda history: np.zeros(7)   # skip the slow baseline; we don't need it here
honest = list(forecast.FEATURES)


def score(name, features):
    forecast.FEATURES = features
    test, _ = forecast.backtest(data, forecast.TEST_START)
    print(f"{name:45} {forecast.wape(test.taps, test.lightgbm) * 100:.1f}% error")


score("Honest model", honest)
score("No holiday information", [f for f in honest if "holiday" not in f])
score("Cheat 1: knows surprise outages and weather", honest + ["service_reduction", "rain", "snow", "temp_c"])
score("Cheat 2: knows how many riders showed up", honest + ["riders_that_day"])