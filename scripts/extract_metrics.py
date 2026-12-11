from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.paths import get_dataset_paths
from src.metrics import extract_all_metrics
from src.metadata_audit import load_all_metadata

if __name__ == "__main__":
    # Get paths and extract both unmasked and lung-masked metrics
    class_names, filepaths, maskpaths = get_dataset_paths()
    df = extract_all_metrics(class_names, filepaths, maskpaths)

    # Attach clinical data source (PadChest, RSNA, Pneumonia-DB, etc.)
    meta_df = load_all_metadata()
    df["merge_key"] = df["image_name"].str.lower()
    df = df.merge(meta_df[["merge_key", "source"]], on="merge_key", how="left").drop(columns=["merge_key"])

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
    ]
    df = df[cols]

    #Display dataframe
    print(f"Extracted metrics for {len(df)} images.")
    print(df.head())

    #Save dataframe
    output_csv = ROOT / "data" / "image_metrics.csv"
    df.to_csv(output_csv, index=False)
    print(f"Saved metrics to {output_csv}")
