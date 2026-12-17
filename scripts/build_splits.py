import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.deduplication import build_deduplicated_splits

def main():
    clean_df = build_deduplicated_splits()
    print("\nSplit counts:")
    print(clean_df["split"].value_counts())
    print("\nClass x Split breakdown:")
    print(clean_df.groupby(["class", "split"]).size().unstack(fill_value=0))

if __name__ == "__main__":
    main()
