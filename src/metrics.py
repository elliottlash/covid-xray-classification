from pathlib import Path
import cv2
import numpy as np
import pandas as pd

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
        
        class_rows.append(
            {
                "image_name": Path(image_path).name,
                "whole_brightness": float(gray_image.mean()),
                "whole_contrast": float(gray_image.std()),
                "avg_contrast": float(avg_contr),
                "avg_brightness": float(avg_bright),
                "laplacian_variance": float(lapl_var),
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
            "avg_contrast", "avg_brightness", "laplacian_variance"
           ]
    return pd.DataFrame(all_rows)[cols]
