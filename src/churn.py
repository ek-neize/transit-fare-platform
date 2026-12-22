"""STAGE 4a - Which riders stop tapping after a disruption? (classification)

One row = one active card x one service change on its home route.
Churned = no taps at all in the 28 days after the change ended.
Run:  python -m src.churn
"""
import json
import duckdb
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src import config as c

SPLIT = "2026-02-01"   # learn from earlier disruptions, test on later ones
FEATURES = ["service_reduction", "duration_days", "is_planned", "taps_prior", "active_days_prior", "weekend_share",
            "tenure_days", "past_disruptions", "ride_ratio_during", "is_occasional", "is_commuter", "is_student"]

SQL = f"""
WITH card_day AS (SELECT card_key, date, count(*) AS taps FROM fact_fare_transactions GROUP BY ALL),
first_seen AS (SELECT card_key, min(date) AS first_date FROM card_day GROUP BY 1),
ev AS (SELECT * FROM dim_service_change WHERE start_date >= DATE '{c.START}' + 60 AND end_date + 28 <= DATE '{c.END}'),
base AS (
  SELECT e.change_id, e.route_id, e.start_date, e.end_date, e.service_reduction, e.is_planned::INT AS is_planned,
    e.end_date - e.start_date + 1 AS duration_days, k.card_key, k.segment,
    sum(d.taps) FILTER (d.date < e.start_date) AS taps_prior,
    count(*) FILTER (d.date < e.start_date) AS active_days_prior,
    coalesce(sum(d.taps) FILTER (d.date < e.start_date AND isodow(d.date) >= 6), 0) AS weekend_taps,
    coalesce(sum(d.taps) FILTER (d.date BETWEEN e.start_date AND e.end_date), 0) AS taps_during,
    count(*) FILTER (d.date > e.end_date) AS days_after
  FROM ev e JOIN dim_card k ON k.home_route = e.route_id
  JOIN card_day d ON d.card_key = k.card_key AND d.date BETWEEN e.start_date - 28 AND e.end_date + 28
  GROUP BY ALL HAVING taps_prior >= 4)
SELECT b.*, weekend_taps / taps_prior AS weekend_share, least(b.start_date - f.first_date, 180) AS tenure_days,
  (SELECT count(*) FROM dim_service_change p WHERE p.route_id = b.route_id AND p.end_date < b.start_date
      AND p.start_date >= f.first_date) AS past_disruptions,
  least(taps_during / (taps_prior / 28.0 * duration_days), 3) AS ride_ratio_during,
  (segment = 'occasional')::INT AS is_occasional, (segment = 'commuter')::INT AS is_commuter,
  (segment = 'student')::INT AS is_student, (days_after = 0)::INT AS churned
FROM base b JOIN first_seen f USING (card_key) ORDER BY end_date, card_key"""


def main():
    con = duckdb.connect(str(c.DB), read_only=True); df = con.execute(SQL).df(); con.close()
    # a training label must be fully known before the first test event starts
    tr = df[pd.to_datetime(df.end_date) + pd.Timedelta(days=28) < SPLIT]
    te = df[pd.to_datetime(df.start_date) >= SPLIT].copy()
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "lightgbm": lgb.LGBMClassifier(n_estimators=150, learning_rate=.03, num_leaves=7, min_child_samples=100,
                                       random_state=c.SEED, n_jobs=2, verbose=-1)}
    res = dict(train_rows=len(tr), test_rows=len(te), test_churn_rate=float(te.churned.mean()), models={})
    mlflow.set_tracking_uri(c.MLFLOW_URI); mlflow.set_experiment("churn-after-disruption")
    for name, m in models.items():
        te[name] = m.fit(tr[FEATURES], tr.churned).predict_proba(te[FEATURES])[:, 1]
        top = te.nlargest(len(te) // 10, name)
        res["models"][name] = dict(roc_auc=roc_auc_score(te.churned, te[name]), pr_auc=average_precision_score(te.churned, te[name]),
                                   brier=brier_score_loss(te.churned, te[name]), mean_predicted=float(te[name].mean()),
                                   top10_lift=float(top.churned.mean() / te.churned.mean()),
                                   top10_share_of_churners=float(top.churned.sum() / te.churned.sum()))
        with mlflow.start_run(run_name=name):
            mlflow.log_metrics(res["models"][name])
    best = max(res["models"], key=lambda k: res["models"][k]["pr_auc"])
    res["best_on_test"] = best
    coef = pd.Series(models["logistic"][-1].coef_[0], FEATURES).sort_values(key=abs, ascending=False)
    res["logistic_drivers_per_std"] = coef.head(6).round(2).to_dict()
    te["risk"] = te["lightgbm"]
    te["risk_band"] = pd.cut(te.risk.rank(pct=True), [0, .5, .9, 1], labels=["low", "medium", "high"]).astype(str)
    c.EXPORTS.mkdir(parents=True, exist_ok=True)
    te.groupby(["route_id", "segment", "risk_band"], as_index=False).agg(
        riders=("card_key", "size"), avg_risk=("risk", "mean"), actual_churn=("churned", "mean")
    ).round(4).to_csv(c.EXPORTS / "churn_risk.csv", index=False)
    (c.RESULTS / "churn.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))


if __name__ == "__main__":
    c.RESULTS.mkdir(exist_ok=True); main()
