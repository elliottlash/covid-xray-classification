from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.paths import get_dataset_paths, get_metrics_csv_path
from src.metrics import extract_all_metrics
from src.metadata_audit import load_all_metadata

if __name__ == "__main__":
    # Get paths and extract both unmasked and lung-masked metrics
    class_names, filepaths, maskpaths = get_dataset_paths()
    df = extract_all_metrics(class_names, filepaths, maskpaths)

    # Attach clinical data source (PadChest, RSNA, Pneumonia-DB, etc.)
    meta_df = load_all_metadata()
    df["key"] = df["image_name"].str.lower()
    df = df.merge(meta_df[["key", "source"]], on="key", how="left").drop(columns=["key"])

    # Reorder columns cleanly
    cols = [
        "image_name",
        "class",
        "source",
        "whole_brightness",
        "whole_contrast",
        "avg_contrast",
        "avg_brightness",
        "laplacian_variance",
        "lung_area_asymmetry",
        "lung_brightness_asymmetry",
        "lower_zone_area_prop",
        "upper_to_lower_brightness_ratio",
        "shannon_entropy", 
        "glcm_homogeneity"
    ]
    df = df[cols]

    #Display dataframe
    print(f"Extracted metrics for {len(df)} images.")
    print(df.head())

    #Save dataframe
    output_csv = get_metrics_csv_path()
    df.to_csv(output_csv, index=False)
    print(f"Saved metrics to {output_csv}")
