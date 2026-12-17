"""
Run metadata source-distribution and unmasked whole-image audits.
Generates source-by-class cross-tabulations, Kruskal-Wallis tests across classes,
and Mann-Whitney U source-confounding checks on healthy (Normal) X-rays using
data/image_metrics.csv. Adapted from @axolotl3000's exploratory notebook
(notebooks/01_data_audit.ipynb, branch step1-data-audit).
"""

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.paths import get_results_dir, get_tables_dir, get_metrics_csv_path
from src.metadata_audit import load_all_metadata, sample_per_class
from src.stats import run_kruskal_wallis, run_mann_whitney_two_group

def main():
    res_dir = get_results_dir()
    tables_dir = get_tables_dir()

    meta = load_all_metadata()

    df = pd.read_csv(get_metrics_csv_path())
    sub = sample_per_class(df, n_per_class=500, seed=42)
    norm_sub = sub[(sub["class"] == "Normal") & (sub["source"].isin(["RSNA", "Pneumonia-DB"]))]

    table1_df = (sub.groupby("class")[["whole_brightness", "whole_contrast"]].mean().round(1).rename(
        columns={"whole_brightness": "Mean Brightness (0-255)", "whole_contrast": "Mean Contrast (Pixel SD)"}))

    pd.crosstab(meta["source"], meta["class"]).to_csv(res_dir / "source_by_class_counts.csv")
    print(f"Saved source_by_class counts to {res_dir / 'source_by_class_counts.csv'}")

    table1_df.to_csv(tables_dir / "table1_unmasked_summary.csv")
    print(f"Saved Table 1 to {tables_dir / 'table1_unmasked_summary.csv'}")

    run_kruskal_wallis(sub, metrics=["whole_brightness", "whole_contrast"]).to_csv(
        res_dir / "unmasked_kruskal_wallis.csv", index=False
    )
    print(f"Saved unmasked Kruskal-Wallis results to {res_dir / 'unmasked_kruskal_wallis.csv'}")

    run_mann_whitney_two_group(
        norm_sub, group_col="source", group_a="RSNA", group_b="Pneumonia-DB",
        metrics=["whole_brightness", "whole_contrast", "avg_brightness", "avg_contrast"],
    ).to_csv(res_dir / "normal_source_confounding_mwu.csv", index=False)
    print(f"Saved Normal source-confounding MWU results to {res_dir / 'normal_source_confounding_mwu.csv'}")

if __name__ == "__main__":
    main()
