from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from covidxray.plotting import plot_intrapulmonary_boxplots
from src.stats import compute_class_means, run_kruskal_wallis, run_posthoc_dunn
from src.paths import get_metrics_csv_path, get_figures_dir, get_tables_dir, get_results_dir

MASKED_METRICS = [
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

    print("=== Mean Intra-Pulmonary Feature Values per Class ===")
    means_df = compute_class_means(df, metrics=MASKED_METRICS)
    print(means_df.round(2), "\n")

    tables_dir = get_tables_dir()
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    table2_df = (means_df[["avg_contrast", "avg_brightness", "laplacian_variance"]].round(2)
                 .rename(
                     columns={
                         "avg_contrast": "Local Contrast (Mean)",
                         "avg_brightness": "Local Brightness (Mean)",
                         "laplacian_variance": "Laplacian Variance (Mean)"
                     }
                 )
                )
    
    table2_df.to_csv(tables_dir / "table2_intrapulmonary_means.csv")
    print(f"Saved Table to {tables_dir / 'table2_intrapulmonary_means.csv'}")

    print("=== Kruskal-Wallis Omnibus Tests ===")
    kw_df = run_kruskal_wallis(df, metrics=MASKED_METRICS)
    print(kw_df.to_string(index=False), "\n")

    res_dir = get_results_dir()
    kw_df.to_csv(res_dir / "intrapulmonary_kw.csv", index=False)
    
    print("=== Post-Hoc Dunn's Tests (Bonferroni-Adjusted p-Values) ===")
    dunn_results = run_posthoc_dunn(df, metrics=MASKED_METRICS)
    for metric, p_matrix in dunn_results.items():
        print(f"--- {metric} ---")
        print(p_matrix, "\n")
        p_matrix.to_csv(res_dir / f"intrapulmonary_dunn_{metric}.csv")

    fig_path = get_figures_dir() / "fig5_intrapulmonary_boxplots.png"
    plot_intrapulmonary_boxplots(df, save_path=fig_path)
