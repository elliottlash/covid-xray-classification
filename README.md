# COVID-19 Detection from Chest X-Ray Images — Metadata Audits, Shortcut Analysis & Classical ML

This project explores whether automated image analysis and machine learning can detect COVID-19 from chest X-ray (CXR) images. Chest X-rays are fast, inexpensive, low-dose, and available in almost every hospital, which makes them a useful complement to RT-PCR testing when that test is unavailable, delayed, or inconclusive.

The goal is to build and evaluate interpretable models that classify a chest X-ray into one of four classes: **COVID-19**, **Normal**, **Lung Opacity** (non-COVID lung infection), and **Viral Pneumonia**. A reliable, bias-audited classifier could serve as a clinical decision-support tool. Specifically, this repository focuses on **dataset source-confounding audits**, **hospital-marker shortcut learning**, **5×5 eroded intra-pulmonary feature engineering**, and **leak-free classical machine learning baselines**.

> **Deep Learning & Grad-CAM Companion Repository:**  
> For our end-to-end convolutional neural network pipeline (DenseNet-121 V3 benchmark: **94.68% accuracy**, **95.47% Macro F1** on 3,123 test images) and Grad-CAM interpretability app, see [`yanqijiao7/covid`]([https://github.com](https://github.com/yanqijiao7/covid)).

---

**Written Report:** Read [Report 1 (`docs/oct26_bds_int_covid_report1.pdf`)](docs/oct26_bds_int_covid_report1.pdf) for our Phase 1 metadata audit, source-confounding analysis, and intra-pulmonary statistical findings.

---

## 1. Dataset

This project uses the **COVID-19 Radiography Database** from Kaggle (21,165 chest X-rays paired with lung segmentation masks, ~1.15 GB)—the original 4-class release, *not* its larger successor COVID-QU-Ex.

Raw image files are excluded from Git. Run `scripts/download_data.py` (see Quickstart below) to fetch the dataset locally via the Kaggle API.

---

## 2. Repository Structure

```text
├── src/                               # Reusable core library modules
│   ├── paths.py                       # Centralized path helpers & class constants
│   ├── metadata_audit.py              # Source mapping & metadata integrity checks
│   ├── metrics.py                     # Whole-image & 5×5 eroded intra-pulmonary feature extraction
│   ├── stats.py                       # Non-parametric hypothesis tests (Kruskal-Wallis, Dunn, MWU)
|   ├── deduplication.py               # Exact-pixel SHA-256 hashing, near-duplicate quarantine, and V3 split alignment 
│   └── models.py                      # Classical ML training & evaluation helpers
├── scripts/                           # CLI entry points for pipeline execution
|   ├── archive/                       # Retired initial plotting and metrics scripts
│   ├── download_data.py               # Downloads the Kaggle dataset locally
|   ├── build_splits.py                # Generates local data/splits.csv
|   ├── generate_figures.py            # Generates figures 0-5
│   ├── extract_metrics.py             # Computes image metrics -> data/image_metrics.csv
│   ├── run_metadata_audit.py          # Runs source-confounding audits, Table 1
│   ├── run_intrapulmonary_stats.py    # Runs intra-pulmonary stats, Table 2
│   └── train_rf_baseline.py           # Trains & evaluates the Random Forest baseline
├── notebooks/                  # Exploratory Jupyter notebooks (reference archive)
│   └── ...                     # Initial EDA & audit notes by axolotl3000 (refactored into src/ in update2)
│
├── docs/                       # Written project deliverables (tracked on GitHub)
│   └── Report_1.pdf            # Phase 1 statistical & metadata audit report
|
│   # Generated locally by the pipeline scripts (gitignored, not tracked on GitHub):
├── data/                       # Local Kaggle dataset, extracted data/image_metrics.csv, data/splits.csv
├── results/                    # Raw machine-readable statistical test CSVs & model logs
└── reports/
    ├── figures/                # Publication-ready report figures (fig0_*.png – fig5_*.png)
    └── tables/                 # Formatted summary tables (table1_*.csv, table2_*.csv)
```

---

## 3. Environment Setup & Quickstart (`uv`)

This project uses [`uv`](https://astral.sh) for deterministic dependency management.

### Step 1: Install Dependencies
```bash
uv sync
```

### Step 2: Configure Kaggle Credentials & Download Data
Ensure your Kaggle API credentials are configured (`~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables), then download the dataset:
```bash
uv run python scripts/download_data.py
```

### Step 3: Run the End-to-End Pipeline
Execute the scripts in the following order to reproduce all extracted metrics, statistical tests, tables, figures, and baseline model results:

```bash
# 1. Extract whole-image and 5×5 eroded intra-pulmonary metrics (21,165 images -> data/image_metrics.csv)
uv run python scripts/extract_metrics.py

# 2. Download highres_pair_review.csv from yanqijiao/covid into data/ and build V3 splits
#    Source: https://github.com
uv run python scripts/build_splits.py

# 2. Fetch near-duplicate review list and build deduplicated V3 splits (-> data/splits.csv)
curl -fL "<SOURCE_URL>" -o data/highres_pair_review.csv
*Source: [yanqijiao/covid highres_pair_review.csv](https://raw.githubusercontent.com/yanqijiao7/covid/refs/heads/main/reports/near_duplicate_audit/highres_review/highres_pair_review.csv
)*
uv run python scripts/build_splits.py
 
# 3. Run metadata & source-confounding audits (outputs Table 1 and results/*.csv)
uv run python scripts/run_metadata_audit.py

# 4. Run intra-pulmonary statistical tests (outputs Table 2 and results/intrapulmonary_*.csv)
uv run python scripts/run_intrapulmonary_stats.py

# 5. Run generate_figures.py (outputs fig0_*.png-fig5_*.png)
uv run python scripts/generate_figures.py

# 6. Train and evaluate the leak-free Random Forest baseline (lung-masked features)
uv run python scripts/train_rf_baseline.py
```

---

## 4. Key Methodology & Anti-Leakage Safeguards

* **Source Confounding & Shortcut Analysis:** Quantifies intensity and contrast shifts across contributing hospital repositories (BIMCV, PadChest, RSNA, SIRM, Eurorad, Pneumonia-DB) to separate true pathology signals from acquisition artifacts.
* **5×5 Morphological Lung-Mask Erosion:** Erodes lung segmentation masks before computing intra-pulmonary features (brightness, local contrast, Laplacian sharpness, left-vs-right lung asymmetry, apical-to-basal zonal ratios, Shannon entropy, and rotation-invariant GLCM homogeneity) to eliminate boundary bleed and external hospital text/markers.
* **Strict Feature-Leakage Guards:** Classical ML baselines (`train_rf_baseline.py`) and intra-pulmonary hypothesis tests (`run_intrapulmonary_stats.py`) are locked exclusively to eroded lung-mask features, preventing whole-image brightness/contrast or raw lung area shortcuts from leaking into downstream models.

---

## 5. Planned Next-Phase Updates (`update3` Remaining Tasks)

* **Statistical Test Upgrades (`src/stats.py` & `scripts/run_intrapulmonary_stats.py`):** Expand omnibus tests, post-hoc tests, and Table 2 to all 9 intra-pulmonary features (adding asymmetry, zonal ratios, Shannon entropy, and GLCM homogeneity), compute epsilon-squared (`ε²`) and pairwise Mann-Whitney rank-biserial (`r`) effect sizes, and export side-by-side raw (`n = 21,165`) vs. deduplicated (`n = 20,927`) results.
* **Leak-Free Classical Modeling & Shortcut Ablations (`src/models.py`):** Benchmark Random Forest, KNN, and Decision Tree on the locked `data/splits.csv` (Macro F1, Balanced Accuracy, per-class Recall), run source-grouped cross-validation (`GroupKFold`) to measure cross-hospital generalization, and evaluate controlled ablations (9 intra-pulmonary vs. 3 baseline masked vs. unmasked whole-image vs. raw lung area).

---
