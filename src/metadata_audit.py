"""
Metadata and unmasked whole-image exploratory audit (Figures 1-4).
Adapted from https://github.com/axolotl3000/covid-xray-classification/tree/step1-data-audit/notebooks.
"""

import numpy as np
import pandas as pd
from src.paths import get_metadata_paths

URL_SOURCE_MAP = {
    "bimcv": "PadChest",
    "COVID-CXNet": "COVID-CXNet",
    "eurorad": "Eurorad",
    "ml-workgroup": "ML-Workgroup",
    "ieee8023": "ieee8023",
    "sirm": "SIRM",
    "rsna": "RSNA",
    "chest-xray-pneumonia": "Pneumonia-DB",
}

def load_all_metadata(xlsx_map=None):
    xlsx_map = xlsx_map or get_metadata_paths()
    tables = []
    for label, path in xlsx_map.items():
        tbl = pd.read_excel(path).copy()
        tbl["class"] = label
        tbl["image_name"] = tbl["FILE NAME"].astype(str) + ".png"
        tbl["key"] = tbl["image_name"].str.lower()
        tables.append(tbl)
    out = pd.concat(tables, ignore_index=True)
    out["source"] = "Unknown"
    for token, name in URL_SOURCE_MAP.items():
        out.loc[out["URL"].astype(str).str.contains(token, na=False), "source"] = name
    assert (out["source"] != "Unknown").all(), "Unmapped URL source found in metadata."
    return out

def sample_per_class(df, n_per_class=500, seed=42):
    rng = np.random.default_rng(seed)
    chunks = []
    for _, grp in df.groupby("class", sort=False):
        ordered = grp.sort_values("image_name").reset_index(drop=True)
        idx = rng.choice(len(ordered), size=n_per_class, replace=False)
        chunks.append(ordered.iloc[idx])
    return pd.concat(chunks, ignore_index=True)
