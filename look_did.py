import duckdb
import numpy as np
import pandas as pd

from src import config, elasticity

con = duckdb.connect(str(config.DB), read_only=True)
data = con.execute(elasticity.SQL).df()

for agency, (day, rise) in config.FARE_CHANGES.items():
    day = pd.Timestamp(day)
    eight_weeks = pd.Timedelta(days=56)
    near = data[(data.date >= day - eight_weeks) & (data.date < day + eight_weeks)]
    near = near[near.service_reduction == 0]                  # ignore disrupted days

    def change(rows):
        """How much did taps per active card move after the fare rise?"""
        before, after = rows[rows.date < day], rows[rows.date >= day]
        return (after.taps.sum() / after.cards.sum()) / (before.taps.sum() / before.cards.sum())

    raised = change(near[near.agency_id == agency])
    others = change(near[near.agency_id != agency])
    effect = raised / others
    print(f"\n{agency}: fares up {rise:.0%} on {day.date()}")
    print(f"  its own ridership:         {raised - 1:+.1%}")
    print(f"  agencies that didn't raise: {others - 1:+.1%}")
    print(f"  effect of the fare rise:   {effect - 1:+.1%}")
    print(f"  elasticity:                {np.log(effect) / np.log(1 + rise):+.2f}")