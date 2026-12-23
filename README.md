# Multi-Agency Transit Fare & Service Impact Platform

## How I built it
I built the first version with an AI assistant, then worked through each stage, testing and questioning it.
The scripts in `explorations/` show that work. One example: I traced a week with 15% forecast error that raised no alarm
to a cooldown rule, and changed it so severe errors always alert.

**Status:** the Streamlit app is complete. The Power BI report is planned; its data files and build guide are included.
## Demo (about 80 seconds)
https://github.com/user-attachments/assets/24a09b8b-9deb-453f-a5f0-d16eb13f779d

## How I built it
I built the first version with an AI assistant, then worked through each stage, testing and questioning it.
The scripts in `explorations/` show that work. One example: I traced a week with 15% forecast error that raised no alarm
to a cooldown rule, and changed it so severe errors always alert.

**Status:** the Streamlit app is complete. The Power BI report is planned; its data files and build guide are included.
How do fare rises, service cuts and disruptions change ridership, revenue and what partner agencies are owed?
This project answers that end to end: raw taps, checked warehouse, models, monitoring, decision tool.

> **All data is synthetic and the agencies are fictional.** Results show that the methods work, not how real riders behave.

```mermaid
flowchart LR
  G[Generator<br/>4.9M raw taps] --> Q{Quality gate}
  Q -->|bad rows| X[Quarantine + reason]
  Q -->|good rows| W[(DuckDB star schema<br/>hashed card keys)]
  W --> F[Forecast<br/>LightGBM vs 3 baselines]
  W --> C[Churn after disruption]
  W --> E[Fare & service elasticity]
  F --> M[MLflow registry]
  M --> D[Drift monitor] -->|alarm + gate| F
  F & C & E --> S[Streamlit what-if app]
  W --> P[Power BI exports]
```

## Run it
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_pipeline.py           # about 2 minutes
python -m pytest -q              # 9 tests
streamlit run app.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Results
| Question | Result |
|---|---|
| 7-day route forecast, 17 unseen weeks | WAPE **6.0%** vs 9.2% for Holt-Winters, the best baseline: **35% lower** (95% CI 17% to 49%) |
| Same, vs last week's value | 48% lower (95% CI 36% to 57%) |
| Who churns after a disruption? | Top 10% by risk score churn **2.9x** as often as average and hold 29% of churners (ROC-AUC 0.70) |
| Fare elasticity, commuters | **-0.16** (95% CI -0.32 to 0.00); the true simulated value is -0.15 |
| Riders lost at 4% every week | Monitored model averages 7.6% error vs 8.5% if never retrained |

## Business takeaways (in the simulated world)
- A 5% fare rise lifts revenue about 3.8%, not 5%, because ridership falls about 1.2%.
- Add a 20% service cut and the same rise loses money: revenue falls 7.8%.
- Occasional riders react most to price and service; commuters least.

## Known limits
- Synthetic data is cleaner than real data, so expect a smaller forecast gain on real taps.
- Elasticity intervals for seniors and occasional riders are wide and include zero.
- Disruption days are harder: 9.7% error against 5.6% on normal days.
- The monitor raised 2 false alarms in 17 calm weeks. The promotion gate rejected both retrained models.
- On the sudden-loss test most of the recovery came from lag features, not from retraining.

## Layout
`src/config.py` settings · `generate` · `warehouse` · `forecast` · `churn` · `elasticity` · `drift` · `scenario` ·
`export_powerbi` · `sql/` schema and marts · `dags/` Airflow · `app.py` · `powerbi/POWER_BI_GUIDE.md` · `tests/`
