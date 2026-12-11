from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.models import train_evaluate_random_forest
from src.paths import get_metrics_csv_path

MASKED_FEATURES = [
    "avg_contrast",
    "avg_brightness",
    "laplacian_variance",
]

if __name__ == "__main__":
    metrics_file = get_metrics_csv_path()

    if not metrics_file.exists():
        print(f"Metrics file not found at {metrics_file}. Please run extract_metrics.py first.")
        sys.exit(1)

    df = pd.read_csv(metrics_file)
    results = train_evaluate_random_forest(df, features=MASKED_FEATURES)

    print(f"Features used: {results['features_used']}")
    print(f"Accuracy: {results['accuracy']:.2%}\n")
    print(results["classification_report"])
