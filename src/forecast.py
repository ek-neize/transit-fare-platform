"""STAGE 3 - Forecast daily taps per route, 7 days ahead. Champion vs challengers.

We replay history: stand on a Sunday, forecast the next 7 days, move on a week, repeat.
Models only see what was knowable on that Sunday (planned closures yes, weather and outages no).
Run:  python -m src.forecast
"""
import json
import warnings
import duckdb
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from src import config as c

warnings.filterwarnings("ignore")
VALID_START, TEST_START = "2026-05-04", "2026-08-03"   # Mondays; test = the final 17 weeks
FEATURES = ["route_code", "day_of_week", "month", "day_of_year", "is_weekend", "is_holiday", "planned_reduction",
            "planned_reduction_lag7", "holiday_lag7", "reduction_mean4", "holiday_mean4", "r7", "r14", "r21", "r28",
            "level_ratio", "horizon"]
PARAMS = dict(objective="l1", n_estimators=400, learning_rate=.03, num_leaves=15, min_child_samples=40,
              subsample=.8, subsample_freq=1, colsample_bytree=.8, random_state=c.SEED, n_jobs=2, verbose=-1)


def load_panel():
    con = duckdb.connect(str(c.DB), read_only=True)
    df = con.execute("SELECT * FROM mart_route_day ORDER BY route_id, date").df(); con.close()
    return df


def wape(y, f):
    """Weighted Absolute Percentage Error: total miss divided by total volume."""
    return float(np.abs(np.asarray(y) - np.asarray(f)).sum() / np.asarray(y).sum())


def add_features(df):
    df = df.sort_values(["route_id", "date"]).copy()
    g = df.groupby("route_id")
    df["route_code"] = df.route_id.map({r: i for i, r in enumerate(c.ROUTES)})
    lags = {k: g.taps.shift(k) for k in (7, 14, 21, 28)}
    df["lag7"] = lags[7]
    df["mean4"] = sum(lags.values()) / 4                      # average of the last 4 same weekdays
    for k in lags: df[f"r{k}"] = lags[k] / df.mean4           # each lag relative to that average
    df["planned_reduction_lag7"] = g.planned_reduction.shift(7)
    df["holiday_lag7"] = g.is_holiday.shift(7).astype(float)
    df["reduction_mean4"] = sum(g.service_reduction.shift(k) for k in lags) / 4
    df["holiday_mean4"] = sum(g.is_holiday.shift(k).astype(float) for k in lags) / 4
    df["horizon"] = df.day_of_week                             # forecasts are made on Sunday night
    w = g.taps.transform(lambda s: s.rolling(7).sum())
    df["_w"] = w
    last = df[df.day_of_week == 7][["route_id", "date", "_w"]].copy()   # latest full week, and four before it
    last["level_ratio"] = last._w / last.groupby("route_id")._w.transform(lambda s: s.rolling(4).mean())
    last["week"] = last.date + pd.Timedelta(days=1)
    df["week"] = df.date - pd.to_timedelta(df.day_of_week - 1, unit="D")
    df = df.drop(columns="_w").merge(last[["route_id", "week", "level_ratio"]], on=["route_id", "week"], how="left")
    for col in ("is_weekend", "is_holiday"): df[col] = df[col].astype(int)
    df["target"] = np.log(df.taps / df.mean4)                  # learn the CHANGE from the recent average
    return df


def fit_lgbm(train):
    train = train.dropna(subset=["mean4", "level_ratio"])
    return lgb.LGBMRegressor(**PARAMS).fit(train[FEATURES], train.target)


def predict_lgbm(model, x):
    return np.exp(model.predict(x[FEATURES])) * x.mean4


def holt_winters(history):
    fit = ExponentialSmoothing(history.to_numpy(float), trend="add", damped_trend=True, seasonal="mul", seasonal_periods=7).fit()
    return fit.forecast(7)


def backtest(df, start, end=None, refit_every=4):
    """Walk forward one week at a time."""
    weeks = sorted(w for w in df.week.unique() if w >= pd.Timestamp(start) and (end is None or w < pd.Timestamp(end)))
    out, model = [], None
    for i, w in enumerate(weeks):
        x = df[df.week == w].copy()
        if i % refit_every == 0:
            model = fit_lgbm(df[df.date < w])
        x["seasonal_naive"], x["four_week_avg"] = x.lag7, x.mean4
        x["lightgbm"] = predict_lgbm(model, x)
        hw = {}
        for r, h in df[df.date < w].groupby("route_id"):
            f = holt_winters(h.taps.tail(182))
            hw.update({(r, w + pd.Timedelta(days=j)): f[j] for j in range(7)})
        x["holt_winters"] = [hw[(r, d)] for r, d in zip(x.route_id, x.date)]
        out.append(x)
    return pd.concat(out), model


MODELS = ["seasonal_naive", "four_week_avg", "holt_winters", "lightgbm"]


def main():
    df = add_features(load_panel())
    valid, _ = backtest(df, VALID_START, TEST_START)
    v = {m: wape(valid.taps, valid[m]) for m in MODELS}
    champion = min(v, key=v.get)                               # chosen on validation...
    test, model = backtest(df, TEST_START)
    t = {m: wape(test.taps, test[m]) for m in MODELS}          # ...reported once on untouched test weeks
    best_base = min((m for m in MODELS if m != "lightgbm"), key=v.get)
    # how sure are we? resample whole weeks 2,000 times
    rng = np.random.default_rng(c.SEED)
    e = test.assign(b=(test.taps - test[best_base]).abs(), m=(test.taps - test.lightgbm).abs(),
                    n=(test.taps - test.seasonal_naive).abs()).groupby("week")[["b", "m", "n"]].sum().to_numpy()
    s = e[rng.integers(0, len(e), (2000, len(e)))].sum(axis=1)
    ci = lambda col: np.percentile(1 - s[:, 1] / s[:, col], [2.5, 97.5]).round(3).tolist()
    res = dict(validation_wape=v, test_wape=t, champion=champion, best_baseline=best_base,
               reduction_vs_best_baseline=1 - t["lightgbm"] / t[best_base], reduction_vs_best_ci95=ci(0),
               reduction_vs_seasonal_naive=1 - t["lightgbm"] / t["seasonal_naive"], reduction_vs_naive_ci95=ci(2),
               test_weeks=len(e))
    q = lambda mask: {m: round(wape(test.taps[mask], test[m][mask]), 4) for m in MODELS}
    res["test_wape_disrupted_days"] = q(test.service_reduction > 0)
    res["test_wape_normal_days"] = q((test.service_reduction == 0) & (test.is_holiday == 0))
    c.RESULTS.mkdir(exist_ok=True)
    (c.RESULTS / "forecast.json").write_text(json.dumps(res, indent=2))
    test[["date", "agency_id", "route_id", "taps", *MODELS]].to_parquet(c.DATA / "forecast_test.parquet", index=False)

    mlflow.set_tracking_uri(c.MLFLOW_URI); mlflow.set_experiment("tap-forecast")
    for m in MODELS:
        with mlflow.start_run(run_name=m):
            mlflow.log_metrics({"valid_wape": v[m], "test_wape": t[m]})
            if m == "lightgbm":
                mlflow.log_params(PARAMS)
                info = mlflow.lightgbm.log_model(model, name="model", registered_model_name="tap-forecast")
    if champion == "lightgbm":
        mlflow.MlflowClient().set_registered_model_alias("tap-forecast", "champion", info.registered_model_version)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
