"""Run every stage in order:  python run_pipeline.py"""
import time
from src import churn, drift, elasticity, export_powerbi, forecast, generate, warehouse

for i, stage in enumerate([generate, warehouse, forecast, churn, elasticity, drift, export_powerbi], 1):
    print(f"\n=== {i}/7 {stage.__name__} ===", flush=True)
    t = time.time(); stage.main(); print(f"done in {time.time() - t:.0f}s")
print("\nAll done. Now run:  streamlit run app.py")
