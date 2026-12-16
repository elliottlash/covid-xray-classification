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
├── src/                        # Reusable core library modules
│   ├── paths.py                # Centralized path helpers & class constants
│   ├── metadata_audit.py       # Source mapping & metadata integrity checks
│   ├── metrics.py              # Whole-image & 5×5 eroded intra-pulmonary feature extraction
│   ├── stats.py                # Non-parametric hypothesis tests (Kruskal-Wallis, Dunn, MWU)
│   └── models.py               # Classical ML training & evaluation helpers
├── scripts/                    # CLI entry points for pipeline execution
│   ├── download_data.py        # Downloads the Kaggle dataset locally
│   ├── extract_metrics.py      # Computes image metrics -> data/image_metrics.csv
│   ├── run_metadata_audit.py   # Runs source-confounding audits & generates Figures 1–4
│   ├── stats_and_figure5.py    # Runs intra-pulmonary stats, Table 2 & Figure 5
│   └── train_rf_baseline.py    # Trains & evaluates the Random Forest baseline
├── notebooks/                  # Exploratory Jupyter notebooks (reference archive)
│   └── ...                     # Initial EDA & audit notes by axolotl3000 (refactored into src/ in update2)
│
├── docs/                       # Written project deliverables (tracked on GitHub)
│   └── Report_1.pdf            # Phase 1 statistical & metadata audit report
|
│   # Generated locally by the pipeline scripts (gitignored, not tracked on GitHub):
├── data/                       # Local Kaggle dataset & extracted data/image_metrics.csv
├── results/                    # Raw machine-readable statistical test CSVs & model logs
└── reports/
    ├── figures/                # Publication-ready report figures (fig1_*.png – fig5_*.png)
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

# 2. Run metadata & source-confounding audits (outputs Table 1, Figures 1–4, and results/*.csv)
uv run python scripts/run_metadata_audit.py

# 3. Run intra-pulmonary statistical tests (outputs Table 2, Figure 5, and results/intrapulmonary_*.csv)
uv run python scripts/stats_and_figure5.py

# 4. Train and evaluate the leak-free Random Forest baseline (lung-masked features)
uv run python scripts/train_rf_baseline.py
```

---

## 4. Key Methodology & Anti-Leakage Safeguards

* **Source Confounding & Shortcut Analysis:** Quantifies intensity and contrast shifts across contributing hospital repositories (BIMCV, PadChest, RSNA, SIRM, Eurorad, Pneumonia-DB) to separate true pathology signals from acquisition artifacts.
* **5×5 Morphological Lung-Mask Erosion:** Erodes lung segmentation masks before computing intra-pulmonary features (brightness, local contrast, Laplacian sharpness, left-vs-right lung asymmetry, apical-to-basal zonal ratios, Shannon entropy, and rotation-invariant GLCM homogeneity) to eliminate boundary bleed and external hospital text/markers.
* **Strict Feature-Leakage Guards:** Classical ML baselines (`train_rf_baseline.py`) and intra-pulmonary hypothesis tests (`stats_and_figure5.py`) are locked exclusively to eroded lung-mask features, preventing whole-image brightness/contrast or raw lung area shortcuts from leaking into downstream models.

---

## 5. Planned Next-Phase Updates (`update3` Remaining Tasks)

* **Pipeline & Plotting Refactor:** Rename `stats_and_figure5.py` to `run_intrapulmonary_stats.py`, consolidate `fig1`–`fig5` into a unified figure-generation script, and audit legacy plotting scripts before archiving.
* **Duplicate Quarantine & Split Alignment:** Filter out the 238 identified duplicates (59 exact-pixel + 179 near-duplicates, leaving 20,927 clean images) and lock a deterministic `data/splits.csv` aligned with `yanqijiao7/covid`.
* **Statistical & Modeling Upgrades:** Wire the 6 newly extracted intra-pulmonary features (asymmetry, zonal ratios, entropy, GLCM homogeneity) into `src/stats.py` (with `ε²` and pairwise Mann-Whitney `r` effect sizes) and benchmark Random Forest, KNN, and Decision Tree across controlled masked vs. unmasked shortcut ablations.

---
