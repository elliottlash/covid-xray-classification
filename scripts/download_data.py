import sys
import kagglehub
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.paths import get_data_dir, get_dataset_root

def main():
    data_dir = get_data_dir()
    dataset_root = get_dataset_root()

    # Check for dataset
    if dataset_root != data_dir and any(dataset_root.iterdir()):
       print(f"Dataset already exists at {dataset_root}")
       return

    # Download latest version
    path = kagglehub.dataset_download("tawsifurrahman/covid19-radiography-database",
            output_dir=str(data_dir))
    print(f"Path to dataset files: {path}")
    print(f"Resolved dataset root: {get_dataset_root()}")

if __name__ == "__main__":
    main()
