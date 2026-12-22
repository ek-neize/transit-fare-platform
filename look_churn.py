import duckdb
import lightgbm as lgb
import pandas as pd

from src import churn, config

con = duckdb.connect(str(config.DB), read_only=True)
data = con.execute(churn.SQL).df()

# learn from earlier disruptions, test on later ones
split = pd.Timestamp(churn.SPLIT)
train = data[pd.to_datetime(data.end_date) + pd.Timedelta(days=28) < split]
test = data[pd.to_datetime(data.start_date) >= split].copy()

model = lgb.LGBMClassifier(n_estimators=150, learning_rate=.03, num_leaves=7, min_child_samples=100,
                           random_state=config.SEED, verbose=-1)
model.fit(train[churn.FEATURES], train.churned)
test["risk"] = model.predict_proba(test[churn.FEATURES])[:, 1]

print("Cases in the test period:", len(test))
print("Actually left:           ", test.churned.sum())
print(f"\nAccuracy if we say 'nobody leaves': {(test.churned == 0).mean():.1%}")
print(f"Accuracy of our model (50% cut-off): {((test.risk > .5) == test.churned).mean():.1%}")

print("\nSort riders by risk, then look at 10 equal groups (10 = highest risk)")
test["group"] = pd.qcut(test.risk.rank(method="first"), 10, labels=range(1, 11))
groups = test.groupby("group", observed=True).churned.agg(cases="size", left="sum")
groups["left_pct"] = (groups.left / groups.cases * 100).round(1)
print(groups)