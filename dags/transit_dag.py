"""Airflow schedule for the pipeline. Airflow only decides WHEN and IN WHAT ORDER; the work stays in src/.

Runs on the 2nd of each month for the month before. If the quality gate fails, training never starts.
"""
import os
import pendulum
from airflow.sdk import dag
from airflow.providers.standard.operators.bash import BashOperator

HOME = os.environ.get("TRANSIT_HOME", "/opt/transit-fare-platform")
PY = os.environ.get("TRANSIT_PYTHON", "python")


@dag(schedule="0 6 2 * *", start_date=pendulum.datetime(2025, 1, 1, tz="America/Toronto"), catchup=False,
     max_active_runs=1, default_args={"retries": 2, "retry_delay": pendulum.duration(minutes=5)}, tags=["transit"])
def transit_fare_platform():
    def step(name, args=""):
        return BashOperator(task_id=name, bash_command=f"cd {HOME} && {PY} -m src.{name} {args}")

    # a run dated 2 April loads 2026-03
    load = step("warehouse", "{{ macros.ds_format(macros.ds_add(ds, -5), '%Y-%m-%d', '%Y-%m') }}")
    load >> [step("forecast"), step("churn"), step("elasticity")] >> step("drift") >> step("export_powerbi")


transit_fare_platform()
