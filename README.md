COVID-19 Detection from Chest X-Ray Images

This project explores whether deep learning can detect COVID-19 from chest X-ray (CXR) images. Chest X-rays are fast, inexpensive, low-dose and available in almost every hospital, which makes them a useful complement to RT-PCR testing when that test is unavailable, delayed or inconclusive.

The goal is to build and compare models that classify a chest X-ray into one of four classes: **COVID-19**, **Normal**, **Lung Opacity** (non-COVID lung infection) and **Viral Pneumonia**. A reliable classifier could serve as a decision-support tool for clinicians.

[COVID-19 Radiography Database](https://www.kaggle.com/tawsifurrahman/covid19-radiography-database) (Kaggle, about 21,000 images with lung masks, ~1.15 GB). This is the original dataset, not its larger successor COVID-QU-Ex. The data is not included in this repository. Run the script download_data.py to get it from Kaggle.

To save dataframe and output use these commands:

uv sync
uv run python scripts/download_data.py
uv run python scripts/extract_metrics.py
uv run python scripts/run_metadata_audit.py
uv run python scripts/stats_and_figure5.py
uv run python scripts/train_rf_baseline.py
