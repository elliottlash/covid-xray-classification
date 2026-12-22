from pathlib import Path
from skimage.feature import graycomatrix, graycoprops
import cv2
import numpy as np
import pandas as pd

from src.stats import get_feature_cols

def average_local_metrics(gray_image, lung_mask, kernel_size=5, eps=10.0):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    image_min = cv2.erode(gray_image, kernel, iterations=1).astype(np.float32)
    image_max = cv2.dilate(gray_image, kernel, iterations=1).astype(np.float32)

    local_contrast = (image_max - image_min) / (image_max + image_min + eps)
    average_contrast = 100.0 * np.mean(local_contrast[lung_mask])

    local_brightness = (image_max + image_min) / (2.0 * 255.0)
    average_brightness = 100.0 * np.mean(local_brightness[lung_mask])

    return average_contrast, average_brightness

def laplacian_variance(gray_image, lung_mask):
    blurred = cv2.GaussianBlur(gray_image, (5,5), 0)
    lap_map = cv2.Laplacian(blurred, cv2.CV_64F, ksize=5)
    return np.var(lap_map[lung_mask])

def compute_lung_asymmetry(gray_img, eroded_mask):
    binary = (eroded_mask > 0).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
    valid = [(i, stats[i, cv2.CC_STAT_AREA], centroids[i][0]) for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= 25]
    
    if len(valid) < 2:
        mid_x = gray_img.shape[1] // 2
        right_mask, left_mask = binary.copy(), binary.copy()
        right_mask[:, mid_x:], left_mask[:, :mid_x] = 0, 0
    else:
        top_two = sorted(sorted(valid, key=lambda x: x[1], reverse=True)[:2], key=lambda x: x[2])
        right_mask = (labels == top_two[0][0]).astype(np.uint8)
        left_mask = (labels == top_two[1][0]).astype(np.uint8)
    
    area_r, area_l = float(np.count_nonzero(right_mask)), float(np.count_nonzero(left_mask))
    
    if area_r + area_l == 0:
        return {"lung_area_asymmetry": np.nan, "lung_brightness_asymmetry": np.nan}
    
    mean_r = float(gray_img[right_mask > 0].mean()) if area_r > 0 else 0.0
    mean_l = float(gray_img[left_mask > 0].mean()) if area_l > 0 else 0.0
    denom_b = mean_r + mean_l
    
    return {
        "lung_area_asymmetry": abs(area_r - area_l) / (area_r + area_l),
        "lung_brightness_asymmetry": abs(mean_r - mean_l) / denom_b if denom_b > 0 else 0.0,
    }

def compute_zonal_metrics(gray_img, eroded_mask):
    ys, _ = np.where(eroded_mask > 0)
    
    if ys.size == 0 or (int(ys.max()) - int(ys.min()) + 1) < 3:
        return {"lower_zone_area_prop": np.nan, "upper_to_lower_brightness_ratio": np.nan}
   
    y_min, y_max = int(ys.min()), int(ys.max())
    height = y_max - y_min + 1
    t1, t2 = y_min + height // 3, y_min + (2 * height) // 3
    binary = eroded_mask > 0
    
    upper_mask, lower_mask = np.zeros_like(binary), np.zeros_like(binary)
    upper_mask[y_min:t1, :] = binary[y_min:t1, :]
    lower_mask[t2 : y_max + 1, :] = binary[t2 : y_max + 1, :]
    
    total_area = float(np.count_nonzero(binary))
    upper_mean = float(gray_img[upper_mask].mean()) if np.any(upper_mask) else np.nan
    lower_mean = float(gray_img[lower_mask].mean()) if np.any(lower_mask) else np.nan
    
    return {
        "lower_zone_area_prop": float(np.count_nonzero(lower_mask)) / total_area if total_area > 0 else np.nan,
        "upper_to_lower_brightness_ratio": upper_mean / lower_mean if (lower_mean and lower_mean > 0) else np.nan,
    }

def compute_shannon_entropy(gray_img, eroded_mask):
    pixels = gray_img[eroded_mask > 0]
    
    if pixels.size == 0:
        return float("nan")
    
    counts = np.bincount(pixels.astype(np.uint8), minlength=256)
    probs = counts[counts > 0] / pixels.size
    
    return float(-np.sum(probs * np.log2(probs)))

def compute_glcm_homogeneity(gray_img, eroded_mask, levels=32):
    
    if np.count_nonzero(eroded_mask) == 0:
        return float("nan")
    
    quantized = np.zeros_like(gray_img, dtype=np.uint8)
    valid = eroded_mask > 0
    quantized[valid] = np.floor((gray_img[valid].astype(np.float32) / 256.0) * (levels - 1)).astype(np.uint8) + 1
    glcm = graycomatrix(quantized, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=levels, symmetric=True, normed=False)
    glcm[0, :, :, :], glcm[:, 0, :, :] = 0, 0
    
    total = glcm.sum(axis=(0, 1), keepdims=True)
    
    if np.any(total == 0):
        return float("nan")
    
    return float(np.mean(graycoprops(glcm.astype(np.float64) / total, "homogeneity")))
    
def metrics_per_class(image_paths, mask_paths):
    class_rows = []
    erode_kernel = np.ones((5,5), np.uint8)

    for image_path, mask_path in zip(image_paths, mask_paths):
        gray_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask.shape != gray_image.shape:
            mask = cv2.resize(mask, (gray_image.shape[1], gray_image.shape[0]), interpolation=cv2.INTER_NEAREST)

        lung_mask = cv2.erode(mask, erode_kernel, iterations=1) > 0
        if not np.any(lung_mask):
            continue

        avg_contr, avg_bright = average_local_metrics(gray_image, lung_mask)
        lapl_var = laplacian_variance(gray_image, lung_mask)
        lung_asym = compute_lung_asymmetry(gray_image, lung_mask)
        zonal_metrics = compute_zonal_metrics(gray_image, lung_mask)
        shannon_entropy = compute_shannon_entropy(gray_image, lung_mask)
        glcm_homogeneity = compute_glcm_homogeneity(gray_image, lung_mask)

        class_rows.append(
            {
                "image_name": Path(image_path).name,
                "whole_brightness": float(gray_image.mean()),
                "whole_contrast": float(gray_image.std()),
                "avg_contrast": float(avg_contr),
                "avg_brightness": float(avg_bright),
                "laplacian_variance": float(lapl_var),
                "lung_area_asymmetry": lung_asym["lung_area_asymmetry"],
                "lung_brightness_asymmetry": lung_asym["lung_brightness_asymmetry"],
                "lower_zone_area_prop": zonal_metrics["lower_zone_area_prop"],
                "upper_to_lower_brightness_ratio": zonal_metrics["upper_to_lower_brightness_ratio"],
                "shannon_entropy": shannon_entropy,
                "glcm_homogeneity": glcm_homogeneity
            }
        )

    return class_rows

def extract_all_metrics(class_names, filepaths, maskpaths):
    all_rows = []
    for cls, fp, mp in zip(class_names, filepaths, maskpaths):
        for row in metrics_per_class(fp, mp):
            row["class"] = cls
            all_rows.append(row)

    cols = ["image_name", "class",
            "whole_brightness", "whole_contrast",
            "avg_contrast", "avg_brightness", "laplacian_variance",
            "lung_area_asymmetry", "lung_brightness_asymmetry",
            "lower_zone_area_prop", "upper_to_lower_brightness_ratio",
            "shannon_entropy", "glcm_homogeneity"
           ]

    return pd.DataFrame(all_rows)[cols]

def get_intrapulmonary_features(df):
    """Derive the 9 eroded intra-pulmonary feature columns dynamically."""
    non_eroded = {"whole_brightness", "whole_contrast", "lung_area_px", "lung_area_ratio"}
    return [c for c in get_feature_cols(df) if c not in non_eroded]

def get_feature_subsets(df):
    """Return ordered ablation feature subsets present in df."""
    subsets = {
        "9_eroded_intrapulmonary": get_intrapulmonary_features(df),
        "3_masked_baseline": ["avg_contrast", "avg_brightness", "laplacian_variance"],
        "2_unmasked_whole_image": ["whole_brightness", "whole_contrast"],
        "2_raw_lung_area": ["lung_area_px", "lung_area_ratio"],
    }
    return {
        label: [c for c in cols if c in df.columns]
        for label, cols in subsets.items()
        if any(c in df.columns for c in cols)
    }
