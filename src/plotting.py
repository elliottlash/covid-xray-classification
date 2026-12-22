import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import cv2

from src.metadata_audit import sample_per_class

def plot_image(img, save_path=None, title=None):
    """
    Plots an image using matplotlib.

    Parameters:
    img (numpy.ndarray): The image to be plotted.
    save_path (str, optional): Path to save the plotted image. If None, the image will not be saved.
    title (str, optional): Title for the plot.
    Returns:
    fig, ax: The matplotlib figure and axes objects.
    """
    fig, ax = plt.subplots(1, figsize=(7, 7), layout="constrained")
    ax.imshow(img, cmap='gray')
    ax.axis('off')  # Hide axes

    if title:
        ax.set_title(title)

    if save_path:
        fig.savefig(save_path)
        print(f"Image saved to {save_path}")
    
    return fig, ax


def read_image(image_path):
    """
    Reads an image from the specified path using OpenCV.

    Parameters:
    image_path (str): Path to the image file.

    Returns:
    numpy.ndarray: The read image.
    """

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found at {image_path}")
    return img


def plot_histogram_classes(data, column, class_col, title=None, xlabel=None, save_path=None, grid=True):
    """
    Plots a histogram for the specified column in the data.

    Parameters:
    data (pandas.DataFrame): The data containing the column to plot.
    column (str): The name of the column to plot.
    class_col (str): The name of the column containing the class labels.
    title (str, optional): Title for the plot.
    xlabel (str, optional): Label for the x-axis.
    save_path (str, optional): Path to save the plotted histogram. If None, the histogram will not be saved.

    Returns:
    fig, ax: The matplotlib figure and axes objects.
    """
   
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.kdeplot(data=data, x=column, common_norm=False,
                hue=class_col, ax=ax)
    ax.set_xlabel(xlabel, fontweight='bold', fontsize=14)
    ax.set_ylabel("Density", fontweight='bold', fontsize=14)
    ax.set_title(title, fontweight='bold', fontsize=17)
    if grid:
        ax.grid(True, linestyle='--', alpha=0.7)

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Image saved to {save_path}")

    return fig, ax


def plot_boxplots_classes(data, column, class_col, title=None, xlabel=None, ylabel=None, save_path=None):
    """
    Plots boxplots for the specified column in the data.

    Parameters:
    data (pandas.DataFrame): The data containing the column to plot.
    column (str): The name of the column to plot.
    class_col (str): The name of the column containing the class labels.
    title (str, optional): Title for the plot.
    xlabel (str, optional): Label for the x-axis.
    save_path (str, optional): Path to save the plotted boxplots. If None, the boxplots will not be saved.

    Returns:
    fig, ax: The matplotlib figure and axes objects.
    """

    fig, ax = plt.subplots(1, figsize=(10, 6))
    sns.boxplot(x=class_col, y=column, data=data, ax=ax)
    ax.set_xlabel(xlabel, fontweight='bold', fontsize=14)
    ax.set_ylabel(ylabel, fontweight='bold', fontsize=14)
    ax.set_title(title, fontweight='bold', fontsize=17)

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Image saved to {save_path}")

    return fig, ax

INTRAPULMONARY_PLOT_CONFIG = {
    "avg_contrast": {
        "title": "Average Local Contrast per Class",
        "ylabel": "Contrast",
    },
    "avg_brightness": {
        "title": "Average Brightness per Class",
        "ylabel": "Brightness",
    },
    "laplacian_variance": {
        "title": "Laplacian Variance per Class",
        "ylabel": "Laplacian Variance",
    },
}

def plot_intrapulmonary_boxplots(data, class_col="class", save_path=None):
    """
    Plots a 3-panel boxplot for intra-pulmonary metrics across diagnostic classes.

    Parameters:
        data (pandas.DataFrame): DataFrame containing extracted metrics and class labels.
        class_col (str): Name of the column containing class labels.
        save_path (str or Path, optional): Path to save the plotted figure.

    Returns:
        fig, axes: The matplotlib figure and axes array.
    """
    metrics = list(INTRAPULMONARY_PLOT_CONFIG.keys())
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), layout="constrained")

    for ax, metric in zip(axes, metrics):
        cfg = INTRAPULMONARY_PLOT_CONFIG[metric]
        sns.boxplot(x=class_col, y=metric, data=data, showfliers=False, ax=ax)
        ax.set_xlabel("")
        ax.set_ylabel(cfg["ylabel"], fontweight="bold", fontsize=14)
        ax.set_title(cfg["title"], fontweight="bold", fontsize=17)
        ax.tick_params(axis="x", rotation=15)

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Image saved to {save_path}")

    return fig, axes
    
def plot_source_distribution(meta_df, save_path=None):
    """Plot stacked bar chart of image counts per data source and class."""
    tab = pd.crosstab(meta_df["source"], meta_df["class"])
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    tab.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title("Image Counts by Data Source and Diagnostic Class", fontweight="bold", fontsize=15)
    ax.set_xlabel("Data Source", fontweight="bold", fontsize=12)
    ax.set_ylabel("Number of Images", fontweight="bold", fontsize=12)
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="Class")

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Image saved to {save_path}")

    return fig, ax

def plot_class_sample_grid(dataset_root, sample_index=0, save_path=None):
    """
    Plot a 3xN grid of sample chest X-rays (row 1), paired lung masks (row 2),
    and mask overlays (row 3) discovered from subdirectories in dataset_root.
    """
    class_dirs = [d for d in dataset_root.iterdir() if d.is_dir() and not d.name.startswith(".")]


    fig, axes = plt.subplots(3, len(class_dirs), figsize=(2.6 * len(class_dirs), 7.8), layout="constrained")

    for col_idx, cls_dir in enumerate(class_dirs):
        img_files = sorted((cls_dir / "images").glob("*.png"))
        if not img_files:
            raise FileNotFoundError(f"No images found in {cls_dir / 'images'}")

        img_path = img_files[min(sample_index, len(img_files) - 1)]
        mask_path = cls_dir / "masks" / img_path.name

        img = read_image(str(img_path))
        mask = read_image(str(mask_path))

        if mask.shape != img.shape:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        ax_img = axes[0, col_idx]
        ax_img.imshow(img, cmap="gray")
        ax_img.set_title(
            f"{cls_dir.name.replace('_', ' ')}\n({img_path.stem})",
            fontweight="bold",
            fontsize=11,
        )

        ax_mask = axes[1, col_idx]
        ax_mask.imshow(mask, cmap="gray")

        ax_ovl = axes[2, col_idx]
        ax_ovl.imshow(img, cmap="gray")
        ax_ovl.imshow(np.ma.masked_where(mask == 0, mask), cmap="cool", alpha=0.35)

        for ax in (ax_img, ax_mask, ax_ovl):
            ax.set_xticks([])
            ax.set_yticks([])

        if col_idx == 0:
            ax_img.set_ylabel("Whole X-Ray", fontweight="bold", fontsize=11)
            ax_mask.set_ylabel("Lung Mask", fontweight="bold", fontsize=11)
            ax_ovl.set_ylabel("Mask Overlay", fontweight="bold", fontsize=11)

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Image saved to {save_path}")

    return fig, axes

def plot_intrapulmonary_9feat_boxplots(data, metrics, class_col="class", save_path=None):
    """Plot a 3x3 grid of boxplots across all 9 intra-pulmonary features by class."""
    n_metrics = len(metrics)
    ncols = 3
    nrows = int(np.ceil(n_metrics / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 4.8 * nrows), layout="constrained")
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, metric in zip(axes_flat, metrics):
        sns.boxplot(x=class_col, y=metric, data=data, showfliers=False, ax=ax)
        label = metric.replace("_", " ").title()
        ax.set_xlabel("")
        ax.set_ylabel(label, fontweight="bold", fontsize=11)
        ax.set_title(label, fontweight="bold", fontsize=13)
        ax.tick_params(axis="x", rotation=15)

    for ax in axes_flat[n_metrics:]:
        ax.set_visible(False)

    fig.suptitle(
        "Intra-Pulmonary Feature Distributions Across Diagnostic Classes (5x5 Eroded Mask)",
        fontweight="bold",
        fontsize=16,
    )

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Image saved to {save_path}")
    return fig, axes

def plot_intrapulmonary_spearman_heatmap(data, metrics, save_path=None):
    """Plot a 9x9 Spearman rank correlation heatmap across intra-pulmonary features."""
    corr = data[metrics].corr(method="spearman")
    labels = [m.replace("_", " ").title() for m in metrics]

    fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Spearman Rank Correlation (ρ)"},
        ax=ax,
    )
    ax.set_title(
        "Spearman Rank Correlation Across Intra-Pulmonary Features",
        fontweight="bold",
        fontsize=15,
    )
    ax.tick_params(axis="x", rotation=35)
    ax.tick_params(axis="y", rotation=0)

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Image saved to {save_path}")
    return fig, ax

def plot_intrapulmonary_scatter_kde(data, class_col="class", n_per_class=400, seed=42, save_path=None):
    """Plot a 2-panel scatter + KDE contour plot for key anatomical and texture feature pairs."""
    if sample_per_class is not None:
        plot_df = (
            data.groupby(class_col, group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), sample_per_class), random_state=seed))
        )
    else:
        plot_df = data

    pairs = [
        (
            "upper_to_lower_brightness_ratio",
            "lung_area_asymmetry",
            "Zonal Brightness Ratio vs. Lung Area Asymmetry",
            "Upper-to-Lower Brightness Ratio",
            "Lung Area Asymmetry",
        ),
        (
            "shannon_entropy",
            "glcm_homogeneity",
            "Shannon Entropy vs. GLCM Homogeneity",
            "Shannon Entropy (bits)",
            "GLCM Homogeneity",
        ),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), layout="constrained")
    for idx, (ax, (x_col, y_col, title, xlabel, ylabel)) in enumerate(zip(axes, pairs)):
        sns.kdeplot(
            data=plot_df,
            x=x_col,
            y=y_col,
            hue=class_col,
            levels=4,
            alpha=0.35,
            legend=False,
            ax=ax,
        )
        sns.scatterplot(
            data=plot_df,
            x=x_col,
            y=y_col,
            hue=class_col,
            alpha=0.45,
            s=18,
            edgecolor=None,
            legend=(idx == 1),
            ax=ax,
        )
        ax.set_title(title, fontweight="bold", fontsize=13)
        ax.set_xlabel(xlabel, fontweight="bold", fontsize=11)
        ax.set_ylabel(ylabel, fontweight="bold", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.4)

    axes[1].legend(title="Class", loc="best")
    fig.suptitle(
        "Joint Distributions of Key Intra-Pulmonary Biomarkers by Class",
        fontweight="bold",
        fontsize=15,
    )

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Image saved to {save_path}")
    return fig, axes
