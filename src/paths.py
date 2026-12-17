from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CLASS_NAMES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]

def get_data_dir():
    folder = REPO_ROOT / "data"
    folder.mkdir(parents=True, exist_ok=True)
    return folder

def get_metrics_csv_path():
    return get_data_dir() / "image_metrics.csv"

def get_dataset_root():
    """Return the root directory containing class folders and .metadata.xlsx files."""
    data_dir = get_data_dir()
    dataset_dir = data_dir / "COVID-19_Radiography_Dataset"
    return dataset_dir if dataset_dir.exists() else data_dir

def get_results_dir():
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir
    
def get_figures_dir():
    figures_dir = REPO_ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir

def get_tables_dir():
    tables_dir = REPO_ROOT / "reports" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    return tables_dir
    
def get_dataset_paths():
    """Return class names, image filepaths, and mask filepaths."""
    dataset_dir = get_dataset_root()
    filepaths = []
    maskpaths = []

    for class_name in CLASS_NAMES:
        imgs = sorted((dataset_dir / class_name / "images").glob("*.png"))
        masks = [dataset_dir / class_name / "masks" / img.name for img in imgs]

        filepaths.append([str(path) for path in imgs])
        maskpaths.append([str(path) for path in masks])

    return CLASS_NAMES, filepaths, maskpaths

def get_metadata_paths():
    """Return a dict mapping each class name to its .metadata.xlsx Path."""
    dataset_dir = get_dataset_root()
    return {
        class_name: dataset_dir / f"{class_name}.metadata.xlsx"
        for class_name in CLASS_NAMES
    }

def get_splits_csv_path():
    return get_data_dir() / "splits.csv"

def get_near_dup_review_csv_path():
    return get_data_dir() / "highres_pair_review.csv"
    
#This file can be run standalone to verify count of images and masks.
if __name__ == "__main__":
    classes, image_files, masks = get_dataset_paths()
    for class_name, image, mask in zip(classes, image_files, masks):
        print(f"{class_name}: {len(image)} images, {len(mask)} masks")
