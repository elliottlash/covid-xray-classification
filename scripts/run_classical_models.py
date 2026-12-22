from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.metrics import get_intrapulmonary_features
from src.models import load_split_dataset, run_benchmark_suite, run_source_group_cv
from src.paths import (
    get_metrics_csv_path,
    get_results_dir,
    get_splits_csv_path,
    get_tables_dir,
)
from src.stats import get_feature_cols

def main():
    metrics_path, splits_path = get_metrics_csv_path(), get_splits_csv_path()
    if not metrics_path.exists() or not splits_path.exists():
        print("Missing image_metrics.csv or splits.csv. Run extract_metrics.py and build_splits.py first.")
        sys.exit(1)
    df_full, splits_df = pd.read_csv(metrics_path), pd.read_csv(splits_path)
    merged_df, train_df, val_df, test_df = load_split_dataset(df_full, splits_df)
    features_9 = get_intrapulmonary_features(merged_df)
    tables_dir, results_dir = get_tables_dir(), get_results_dir()

    bench_df, cms = run_benchmark_suite(train_df, val_df, test_df, features_9)
    bench_df.round(4).to_csv(tables_dir / "table5_classical_models_benchmark.csv", index=False)
    for cm_name, cm_df in cms.items():
        cm_df.to_csv(results_dir / f"cm_{cm_name}.csv")
    print("\n=== Classical Models Benchmark (Locked Splits) ===")
    print(bench_df[["model", "split", "accuracy", "balanced_accuracy", "macro_f1"]].round(4).to_string(index=False))

    fold_df, cv_summary = run_source_group_cv(merged_df, features_9)
    fold_df.round(4).to_csv(results_dir / "groupkfold_source_folds.csv", index=False)
    cv_summary.round(4).to_csv(tables_dir / "table6_groupkfold_source_cv.csv")
    print("\n=== Source-Grouped Cross-Validation (GroupKFold) ===")
    print(cv_summary.round(4).to_string())

if __name__ == "__main__":
    main()
