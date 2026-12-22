"""STAGE 5 - Notice when the world changes, then retrain.

We inject two different shocks into METRO in the final 13 weeks and compare a frozen model with one
that a monitor retrains:
  step   - 30% of riders vanish overnight, then things are stable
  slide  - 4% of riders are lost every single week
  none   - a control run, to count false alarms
Run:  python -m src.drift
"""
import json
import mlflow
import numpy as np
import pandas as pd
import lightgbm as lgb
from src import config as c
from src.forecast import FEATURES, PARAMS, add_features, load_panel, predict_lgbm, wape

SHOCK, STEP_LOSS, WEEKLY_LOSS = "2026-08-31", .30, .04
WAPE_LIMIT, PSI_LIMIT, COOLDOWN = 1.3, .25, 2


def psi(expected, actual, bins=5):
    """Population Stability Index: how different two distributions look. Above 0.25 is 'large'."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    a, b = (np.histogram(v, edges)[0] / len(v) + 1e-4 for v in (expected, actual))
    return float(((b - a) * np.log(b / a)).sum())


def fit_recent(train, end, boost=1.0):
    """After an alarm, recent weeks count for more, so the model learns the new pattern."""
    t = train.dropna(subset=["mean4", "level_ratio"])
    w = np.where(t.date >= end - pd.Timedelta(days=28), boost, 1.0)
    return lgb.LGBMRegressor(**PARAMS).fit(t[FEATURES], t.target, sample_weight=w)


def run(panel, shock):
    p = panel.copy()
    k = ((p.date - pd.Timestamp(SHOCK)).dt.days // 7 + 1).clip(lower=0)       # weeks since the shock
    keep = {"none": 1.0, "step": np.where(k > 0, 1 - STEP_LOSS, 1.0), "slide": (1 - WEEKLY_LOSS) ** k}[shock]
    p["taps"] = np.where(p.agency_id == "METRO", (p.taps * keep).round(), p.taps)
    df = add_features(p)
    start = pd.Timestamp("2026-08-03")
    train = df[df.date < start]
    frozen = live = fit_recent(train, start)
    ref = train[train.date >= start - pd.Timedelta(days=182)].dropna(subset=["level_ratio"])
    # expected error = median weekly error on the 13 weeks before launch, from a model that never saw them
    cut = start - pd.Timedelta(days=91)
    probe, hold = fit_recent(df[df.date < cut], cut), df[(df.date >= cut) & (df.date < start)]
    normal = float(np.median([wape(g.taps, predict_lgbm(probe, g)) for _, g in hold.groupby("week")]))
    log, wait = [], 0
    for w in sorted(df.week[df.date >= start].unique()):
        x = df[df.week == w]
        e_frozen, e_live = wape(x.taps, predict_lgbm(frozen, x)), wape(x.taps, predict_lgbm(live, x))
        window = df[(df.week <= w) & (df.week > w - pd.Timedelta(days=28))]
        shift = psi(ref.level_ratio, window.level_ratio)
        alarm = e_live > WAPE_LIMIT * normal and (wait == 0 or e_live > 2 * normal)
        log.append(dict(week=str(w.date()), frozen_wape=round(e_frozen, 4), monitored_wape=round(e_live, 4),
                        psi_level=round(shift, 3), input_warning=shift > PSI_LIMIT, alarm=bool(alarm), promoted=False))
        wait = max(wait - 1, 0)
        if alarm:                                    # the week is over, so its data is now fair to learn from
            wait = COOLDOWN
            trial = fit_recent(df[df.date < w], w, boost=15)          # gate: must beat the live model on this
            if wape(x.taps, predict_lgbm(trial, x)) < e_live:         # week, which it has NOT trained on
                now = w + pd.Timedelta(days=7)
                live, log[-1]["promoted"] = fit_recent(df[df.date < now], now, boost=15), True
    return pd.DataFrame(log), normal


def main():
    panel, res = load_panel(), {}
    mlflow.set_tracking_uri(c.MLFLOW_URI); mlflow.set_experiment("drift-simulation")
    for shock in ("none", "step", "slide"):
        log, normal = run(panel, shock)
        after = log[log.week >= SHOCK]
        res[shock] = dict(alarms=int(log.alarm.sum()), promoted=int(log.promoted.sum()),
                          input_warnings=int(log.input_warning.sum()),
                          first_alarm=next(iter(after.week[after.alarm]), None),
                          frozen_wape=round(after.frozen_wape.mean(), 4), monitored_wape=round(after.monitored_wape.mean(), 4),
                          weeks=log.to_dict("records"))
        with mlflow.start_run(run_name=shock):
            for i, r in enumerate(log.itertuples()):
                mlflow.log_metrics({"frozen_wape": r.frozen_wape, "monitored_wape": r.monitored_wape, "psi": r.psi_level}, step=i)
        print(shock, {k: v for k, v in res[shock].items() if k != "weeks"}); print(log.to_string(index=False))
    out = dict(shock_week=SHOCK, normal_weekly_wape=round(normal, 4), alarm_threshold=round(WAPE_LIMIT * normal, 4), scenarios=res)
    c.RESULTS.mkdir(exist_ok=True); (c.RESULTS / "drift.json").write_text(json.dumps(out, indent=2))
    print("alarm threshold", out["alarm_threshold"])


if __name__ == "__main__":
    main()
