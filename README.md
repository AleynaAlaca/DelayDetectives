# DelayDetectives

**SE3513 Introduction to Machine Learning** — Predicting Flight Arrival Delays

Predict how late a US domestic flight will arrive, using only information that is known before the flight.
Models are compared against a simple median baseline. The final model is used in a website.

- **Data:** [2015 Flight Delays and Cancellations](https://www.kaggle.com/datasets/usdot/flight-delays) (USDOT, CC0): `flights.csv`, `airlines.csv`, `airports.csv` in `data/raw/`.
- **Split:** by day, stratified by month — in every month, 70% of the days go to train, 15% to validation, 15% to test (all flights of a day stay together). This replaced a first month-based split (train Jan–Aug, validation Sep–Oct, test Nov–Dec), which gave very different parts; see [Phase 3](reports/phase3_report.md).
- **Tasks:**
  - Regression: arrival delay in minutes (metric: MAE)
  - Classification: will the flight be more than 15 minutes late? (metrics: accuracy, precision, recall, F1, ROC-AUC)

## Repository layout

| Folder | Content |
|---|---|
| `src/` | Code for each phase (`phase0_...py` … `phase9_...py`) and the shared modules `preprocess.py`, `features.py`, `predict.py` |
| `data/raw/` | The dataset (three CSV files) |
| `data/outputs/` | Everything the phases write (cleaned data, splits, tables, charts) |
| `run_all.py` | Runs all phases in order |
| `reports/` | One report per phase |
| `results/` | Small outputs: tables and plots |
| `model/` | Final models and tables for the website (Phase 8); used with `src/predict.py` |
| `docs/` | Original project plan |

## Progress

| Phase | Content | Status | Report |
|---|---|---|---|
| 0 | Environment & setup | ✅ Done | [phase0_report.md](reports/phase0_report.md) |
| 1 | Data audit | ✅ Done | [phase1_report.md](reports/phase1_report.md) |
| 2 | October airport code fix | ✅ Done | [phase2_report.md](reports/phase2_report.md) |
| 3 | Cleaning, filtering, split | ✅ Done | [phase3_report.md](reports/phase3_report.md) |
| 4 | Preprocessing | ✅ Done | [phase4_report.md](reports/phase4_report.md) |
| 5 | Regression model comparison (validation only) | ✅ Done | [phase5_report.md](reports/phase5_report.md) |
| 6 | Classification model comparison (validation only) | ✅ Done | [phase6_report.md](reports/phase6_report.md) |
| 6b | Feature engineering (validation only) | ✅ Done | [phase6b_report.md](reports/phase6b_report.md) |
| 6c | CatBoost comparison (validation only, added after Phase 7) | ✅ Done | [phase6c_report.md](reports/phase6c_report.md) |
| 7 | Final test evaluation | ✅ Done | [phase7_report.md](reports/phase7_report.md) |
| 8 | Model export for the website | ✅ Done | [phase8_report.md](reports/phase8_report.md) |
| 9 | Presentation charts | ✅ Done | [phase9_report.md](reports/phase9_report.md) |

## Running the project

Everything runs on a normal computer with Python; no notebook service is needed. (The project was developed in Kaggle notebooks; the reports still mention that environment.)

1. **Python and libraries:** Python **3.13** (3.10–3.13 work; **3.14 does not**, because the pinned library versions have no ready-made packages for it). In the project folder:
   `pip install -r requirements.txt`
   On Windows with several Python versions, choose 3.13 explicitly: `py -3.13 -m pip install -r requirements.txt`, then `py -3.13 run_all.py`.
2. **Data:** check that `flights.csv`, `airlines.csv` and `airports.csv` are in `data/raw/`.
3. **Run all phases:** `python run_all.py` (from the project folder). Or run one phase at a time, in order: `python src/phase0_environment_setup.py`, then `phase1`, `phase2`, …
4. **VS Code:** open the project folder. The phase files contain `# %%` cells, so with the Python and Jupyter extensions each step can be run like a notebook cell (*Run Cell*) and its tables and charts are shown next to the code.

Each phase finds the files of the earlier phases in `data/outputs/` by name. Phase 8 writes the final model to `model/`, the folder the website and `src/predict.py` use.

| Note | |
|---|---|
| Memory | 16 GB RAM recommended (5.8 million flights) |
| Internet | Phase 2 downloads two small airport code tables from the BTS website |
| Time | Phase 6c (CatBoost) alone takes about 2.5 hours and Phase 5 (Random Forest) about 25 minutes on Kaggle's CPU; the whole `run_all.py` can take roughly 3–5 hours, depending on the computer. To skip CatBoost, put a `#` in front of `"phase6c_catboost"` in `run_all.py` |

### Using the trained model only (no training)
With the files of `model/` in place, the model can be used directly; no data and no training are needed:
```python
import sys
sys.path.append("src")
import predict

files = predict.load_model_files("model")
print(predict.predict_flight(files, "AA", "JFK", "LAX", "2026-12-23", 1900))
```
The `.joblib` files are the trained models saved with `joblib`; they load only with the library versions in `requirements.txt` (especially `lightgbm` and `scikit-learn`). Like any pickle-based file, only load `.joblib` files from a trusted source.
Library versions: [requirements.txt](requirements.txt). Random seed: `42`.
