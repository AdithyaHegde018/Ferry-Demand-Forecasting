"""Run chronological model evaluation and export metrics to reports/."""
from pathlib import Path
import sys
import pandas as pd
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from src.forecasting import load_data, evaluate_models, data_quality

df = load_data(ROOT / "data.csv")
print("Data quality:")
for k, v in data_quality(df).items():
    print(f"{k}: {v}")
for target in ["Sales", "Redemptions"]:
    print(f"\nEvaluating {target}...")
    result = evaluate_models(df, target, max_years=5)
    output = ROOT / "reports" / f"{target.lower()}_model_comparison.csv"
    result.to_csv(output, index=False)
    print(result[["Model", "MAE", "RMSE", "MAPE_nonzero_pct", "Peak_miss_rate_pct"]].to_string(index=False))
    print(f"Saved: {output}")
