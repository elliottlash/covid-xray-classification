"""
Run metadata source-distribution and unmasked whole-image audits (Figures 1-4).
Generates source-by-class cross-tabulations, Kruskal-Wallis tests across classes,
and Mann-Whitney U source-confounding checks on healthy (Normal) X-rays using
data/image_metrics.csv. Adapted from @axolotl3000's exploratory notebook
(notebooks/01_data_audit.ipynb, branch step1-data-audit).
"""

from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.metadata_audit import load_all_metadata, sample_per_class
from src.stats import run_kruskal_wallis, run_mann_whitney_two_group
from src.covidxray.plotting import plot_source_distribution, plot_boxplots_classes

def main():
    res_dir = ROOT / "results"
    fig_dir = ROOT / "reports" / "figures"
    tables_dir = ROOT / "reports" / "tables"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    meta = load_all_metadata()
    pd.crosstab(meta["source"], meta["class"]).to_csv(res_dir / "source_by_class_counts.csv")
    plot_source_distribution(meta, save_path=fig_dir / "fig1_source_distribution.png")

    df = pd.read_csv(ROOT / "data" / "image_metrics.csv")
    sub = sample_per_class(df, n_per_class=500, seed=42)

    table1_df = (sub.groupby("class")[["whole_brightness", "whole_contrast"]].mean().round(1).rename(
        columns={"whole_brightness": "Mean Brightness (0-255)", "whole_contrast": "Mean Contrast (Pixel SD)"}))

    table1_df.to_csv(tables_dir / "table1_unmasked_summary.csv")
    print(f"Saved Table 1 to {tables_dir / 'table1_unmasked_summary.csv'}")

    run_kruskal_wallis(sub, metrics=["whole_brightness", "whole_contrast"]).to_csv(
        res_dir / "unmasked_kruskal_wallis.csv", index=False
    )

    plot_boxplots_classes(
        sub, column="whole_brightness", class_col="class",
        title="Whole-Image Mean Intensity per Class (n=500/class)",
        xlabel="Class", ylabel="Mean Intensity (0-255)",
        save_path=fig_dir / "fig2_unmasked_brightness.png",
    )
    plot_boxplots_classes(
        sub, column="whole_contrast", class_col="class",
        title="Whole-Image Std Dev per Class (n=500/class)",
        xlabel="Class", ylabel="Intensity Std Dev (0-255)",
        save_path=fig_dir / "fig3_unmasked_contrast.png",
    )

    norm_sub = sub[(sub["class"] == "Normal") & (sub["source"].isin(["RSNA", "Pneumonia-DB"]))]
    run_mann_whitney_two_group(
        norm_sub, group_col="source", group_a="RSNA", group_b="Pneumonia-DB",
        metrics=["whole_brightness", "whole_contrast", "avg_brightness", "avg_contrast"],
    ).to_csv(res_dir / "normal_source_confounding_mwu.csv", index=False)

    plot_boxplots_classes(
        norm_sub, column="whole_brightness", class_col="source",
        title="Whole-Image Brightness in Normal X-Rays by Source",
        xlabel="Data Source", ylabel="Mean Intensity (0-255)",
        save_path=fig_dir / "fig4_normal_source_confounding.png",
    )

if __name__ == "__main__":
    main()
