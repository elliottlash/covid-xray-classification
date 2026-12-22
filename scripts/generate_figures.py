import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.paths import get_dataset_root, get_figures_dir, get_metrics_csv_path, get_splits_csv_path,
from src.metadata_audit import load_all_metadata, sample_per_class
from src.plotting import (plot_class_sample_grid, plot_source_distribution, plot_boxplots_classes, 
    plot_intrapulmonary_boxplots, plot_intrapulmonary_9feat_boxplots, plot_intrapulmonary_scatter_kde,
    plot_intrapulmonary_spearman_heatmap,
)
from src.stats import get_feature_cols

def main():
  
  meta = load_all_metadata()
  df = pd.read_csv(get_metrics_csv_path())
  sub = sample_per_class(df, n_per_class=500, seed=42)
  norm_sub = sub[(sub["class"] == "Normal") & (sub["source"].isin(["RSNA", "Pneumonia-DB"]))]
  fig_dir = get_figures_dir()

  #Figure 0
  plot_class_sample_grid(dataset_root=get_dataset_root(), save_path=fig_dir / "fig0_class_samples_and_masks.png")

  #Figure 1
  plot_source_distribution(meta, save_path=fig_dir / "fig1_source_distribution.png")

  #Figure 2
  plot_boxplots_classes(                                  
        sub, column="whole_brightness", class_col="class",
        title="Whole-Image Mean Intensity per Class (n=500/class)",
        xlabel="Class", ylabel="Mean Intensity (0-255)",
        save_path=fig_dir / "fig2_unmasked_brightness.png",
  )

  #Figure 3
  plot_boxplots_classes(
        sub, column="whole_contrast", class_col="class",
        title="Whole-Image Std Dev per Class (n=500/class)",
        xlabel="Class", ylabel="Intensity Std Dev (0-255)",
        save_path=fig_dir / "fig3_unmasked_contrast.png",
  )

  #Figure 4
  plot_boxplots_classes(
        norm_sub, column="whole_brightness", class_col="source",
        title="Whole-Image Brightness in Normal X-Rays by Source",
        xlabel="Data Source", ylabel="Mean Intensity (0-255)",
        save_path=fig_dir / "fig4_normal_source_confounding.png",
  )

  #Figure 5
  plot_intrapulmonary_boxplots(df, save_path=fig_dir / "fig5_intrapulmonary_boxplots.png") # Figure 5

  #Figures 6* through 8*
    features_9 = [
        c for c in get_feature_cols(df)
        if not c.startswith("whole_") and not c.startswith("lung_area_")
    ]

    splits_path = get_splits_csv_path()
    if splits_path.exists():
        splits_df = pd.read_csv(splits_path)
        join_col = "filename" if "filename" in df.columns else df.columns[0]
        df_clean = df[df[join_col].isin(splits_df[join_col])].copy()
    else:
        df_clean = df

    #Figure 6*
    plot_intrapulmonary_9feat_boxplots(
        df_clean,
        metrics=features_9,
        save_path=fig_dir / "fig6*_intrapulmonary_9feat_boxplots.png",
    )

    #Figure 7*
    plot_intrapulmonary_spearman_heatmap(
        df_clean,
        metrics=features_9,
        save_path=fig_dir / "fig7*_intrapulmonary_spearman_heatmap.png",
    )

    #Figure 8*
    plot_intrapulmonary_scatter_kde(
        df_clean,
        save_path=fig_dir / "fig8*_intrapulmonary_scatter_kde.png",
    )


if __name__ == "__main__":
    main()
