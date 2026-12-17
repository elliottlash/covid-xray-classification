import hashlib
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import ImageF
from sklearn.model_selection import train_test_split

from src.paths import (
    get_dataset_root,
    get_metrics_csv_path,
    get_near_dup_review_csv_path,
    get_splits_csv_path,
)

def compute_image_hash_and_area(image_path, mask_path):
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        header = f"RGB:{w}x{h}:".encode("utf-8")
        sha = hashlib.sha256(header + rgb.tobytes()).hexdigest()

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Mask not found at {mask_path}")
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    eroded = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1)
    lung_area = int(np.count_nonzero(eroded > 0))
    return sha, lung_area

def load_near_duplicate_keys(review_csv_path):
    review_df = pd.read_csv(review_csv_path)
    flagged = review_df[review_df["status"] == "REVIEW"]
    quarantine = set()
    for row in flagged.itertuples(index=False):
        quarantine.add((row.label_a, Path(row.path_a).name))
        quarantine.add((row.label_b, Path(row.path_b).name))
    return quarantine

def build_deduplicated_splits():
    df = pd.read_csv(get_metrics_csv_path()).sort_values(["class", "image_name"]).reset_index(drop=True)
    root = get_dataset_root()

    hashes, areas = zip(*[
        compute_image_hash_and_area(
            root / r["class"] / "images" / r["image_name"],
            root / r["class"] / "masks" / r["image_name"],
        )
        for _, r in df.iterrows()
    ])
    df["pixel_sha256"] = hashes
    df["lung_area"] = areas

    unique_df = df.drop_duplicates(subset=["pixel_sha256"], keep="first").reset_index(drop=True)

    train_df, temp_df = train_test_split(
        unique_df, test_size=0.30, stratify=unique_df["class"], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["class"], random_state=42
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")
    split_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    quarantine = load_near_duplicate_keys(get_near_dup_review_csv_path())
    mask_keep = [
        (r["class"], r["image_name"]) not in quarantine
        for _, r in split_df.iterrows()
    ]
    clean_df = split_df[mask_keep].reset_index(drop=True)

    out_cols = ["image_name", "class", "source", "split", "lung_area", "pixel_sha256"]
    splits_path = get_splits_csv_path()
    clean_df[out_cols].to_csv(splits_path, index=False)
    print(f"Saved {len(clean_df)} clean rows to {splits_path}")
    return clean_df

def load_clean_metrics():
    splits_df = pd.read_csv(get_splits_csv_path())
    metrics_df = pd.read_csv(get_metrics_csv_path())
    return pd.merge(splits_df, metrics_df, on=["image_name", "class", "source"], how="inner")
