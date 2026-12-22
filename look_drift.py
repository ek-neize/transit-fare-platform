import json

import pandas as pd

results = json.load(open("results/drift.json"))
print(f"Alarm rings when weekly error goes above {results['alarm_threshold']:.1%}")

names = {"none": "NOTHING HAPPENS", "step": "30% OF METRO RIDERS VANISH OVERNIGHT", "slide": "METRO LOSES 4% OF RIDERS EVERY WEEK"}
for key, name in names.items():
    weeks = pd.DataFrame(results["scenarios"][key]["weeks"])
    table = pd.DataFrame({
        "week": weeks.week,
        "never_retrained": (weeks.frozen_wape * 100).round(1),
        "monitored": (weeks.monitored_wape * 100).round(1),
        "alarm": weeks.alarm.map({True: "ALARM", False: ""}),
        "new_model": weeks.promoted.map({True: "PROMOTED", False: ""}),
    })
    print(f"\n{name} (trouble starts {results['shock_week']})")
    print(table.to_string(index=False))