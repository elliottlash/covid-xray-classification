from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.stats import (
    METADATA_COLS, get_feature_cols, compute_class_means, compute_class_medians_iqr, 
    run_kruskal_wallis, run_posthoc_dunn, run_pairwise_mann_whitney,
)
                    
from src.paths import get_metrics_csv_path, get_tables_dir, get_results_dir, get_splits_csv_path

LEGACY_TABLE2_RENAME = {
    "avg_contrast": "Local Contrast (Mean)",
    "avg_brightness": "Local Brightness (Mean)",
    "laplacian_variance": "Laplacian Variance (Mean)",
}

def select_intrapulmonary_features(df):
    """Derive the 9 eroded intra-pulmonary feature columns dynamically."""
    numeric_cols = get_feature_cols(df)
    NON_ERODED_COLS = {"whole_brightness", "whole_contrast", "lung_area_px", "lung_area_ratio"}
    eroded_features = [c for c in get_feature_cols(df) if c not in NON_ERODED_COLS]
    return eroded_features

def run_dataset_suite(df, metrics, suffix, tables_dir, results_dir):
    """Run descriptive summaries, Kruskal-Wallis, Dunn's, and pairwise Mann-Whitney for one dataset."""
    is_dedup = suffix == "_dedup"
    label = "Deduplicated" if is_dedup else "Full"
    table_num = 4 if is_dedup else 3
    print(f"\n=== 9-Feature Intra-Pulmonary Suite: {label} (n = {len(df)}) ===")

    means_df = compute_class_means(df, metrics=metrics)
    means_path = tables_dir / f"table{table_num}a_intrapulmonary_means_9feat{suffix}.csv"
    means_df.round(4).to_csv(means_path)
    print(f"Saved Table {table_num}a (means) to {means_path}")

    medians_df = compute_class_medians_iqr(df, metrics=metrics)
    medians_path = tables_dir / f"table{table_num}b_intrapulmonary_medians_9feat{suffix}.csv"
    medians_df.round(4).to_csv(medians_path)
    print(f"Saved Table {table_num}b (medians + IQR) to {medians_path}")

    kw_df = run_kruskal_wallis(df, metrics=metrics)
    kw_path = results_dir / f"intrapulmonary_kw_9feat{suffix}.csv"
    kw_df.to_csv(kw_path, index=False)
    print("\n--- Kruskal-Wallis Omnibus Results (9 Features) ---")
    print(kw_df.round({"H_statistic": 2, "epsilon_squared": 4}).to_string(index=False))
    print(f"Saved Kruskal-Wallis results to {kw_path}")

    dunn_map = run_posthoc_dunn(df, metrics=metrics)
    for col, p_mat in dunn_map.items():
        p_mat.to_csv(results_dir / f"intrapulmonary_dunn_{col}{suffix}.csv")
    print(f"Saved {len(dunn_map)} post-hoc Dunn matrices to {results_dir}/intrapulmonary_dunn_*{suffix}.csv")

    mw_df = run_pairwise_mann_whitney(df, metrics=metrics)
    mw_path = results_dir / f"intrapulmonary_pairwise_mw_9feat{suffix}.csv"
    mw_df.to_csv(mw_path, index=False)
    sig_count = int(mw_df["significant_alpha_0.05"].sum())
    print(f"Saved pairwise Mann-Whitney ({sig_count}/{len(mw_df)} significant pairs) to {mw_path}")

def main():
    metrics_path = get_metrics_csv_path()
    if not metrics_path.exists():
        print(f"Missing metrics CSV: {metrics_path}. Please run extract_metrics.py first.")
        sys.exit(1)

    df_full = pd.read_csv(metrics_path)
    features_9 = select_intrapulmonary_features(df_full)
    tables_dir = get_tables_dir()
    results_dir = get_results_dir()

    # Preserve legacy Table 2 with exact original headers
    legacy_cols = list(LEGACY_TABLE2_RENAME.keys())
    means_full_df = compute_class_means(df_full, metrics=features_9)
    table2_df = means_full_df[legacy_cols].round(2).rename(columns=LEGACY_TABLE2_RENAME)
    table2_path = tables_dir / "table2_intrapulmonary_means.csv"
    table2_df.to_csv(table2_path)
    print(f"Saved legacy Table 2 to {table2_path}")

    # Preserve legacy 3-feature Kruskal-Wallis results with original 4 columns
    legacy_kw_cols = ["metric", "H_statistic", "p_value", "significant_alpha_0.05"]
    legacy_kw_df = run_kruskal_wallis(df_full, metrics=legacy_cols)[legacy_kw_cols]
    legacy_kw_df.to_csv(results_dir / "intrapulmonary_kw.csv", index=False)
    print(f"Saved legacy Kruskal-Wallis to {results_dir / 'intrapulmonary_kw.csv'}")

    # Run 9-feature suite on full dataset (n = 21,165)
    run_dataset_suite(df_full, features_9, "", tables_dir, results_dir)

    # Run 9-feature suite on deduplicated dataset (n = 20,927)
    splits_path = get_splits_csv_path()
    if splits_path.exists():
        splits_df = pd.read_csv(splits_path)
        join_col = "filename" if "filename" in df_full.columns else df_full.columns[0]
        df_dedup = df_full[df_full[join_col].isin(splits_df[join_col])].copy()
        run_dataset_suite(df_dedup, features_9, "_dedup", tables_dir, results_dir)
    else:
        print(f"Splits CSV not found at {splits_path}; skipping _dedup run.")

if __name__ == "__main__":
    main()
