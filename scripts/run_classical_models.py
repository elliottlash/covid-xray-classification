from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.models import load_split_dataset, run_benchmark_suite, run_source_group_cv
from src.paths import (
    get_metrics_csv_path,
    get_results_dir,
    get_splits_csv_path,
    get_tables_dir,
)
from src.stats import get_feature_cols
