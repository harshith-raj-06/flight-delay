# Flight Departure Delay Prediction (T−2h)

Predict whether a scheduled flight at **ATL**, **ORD**, or **LAX** departs at least 15 minutes late (`LATE = DepDel15`) using only features available two hours before scheduled departure (`T−2h`), built from 2025 BTS on-time performance and IEM ASOS airport weather.

For full methodology, experimental results, and analysis, see [`project_analysis/Flight_Delay_Concise_Report.pdf`](project_analysis/Flight_Delay_Concise_Report.pdf).

---

## 1. Environment Setup

Run all commands from the repository root using **Python 3.12+**.

1. **Create and activate a virtual environment:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate        # macOS / Linux
   # .venv\Scripts\activate         # Windows (Command Prompt / PowerShell)
   ```

2. **Install dependencies:**

   ```bash
   python -m pip install -r requirements.txt
   ```

   *(Optional)* To retrain all boosting models or regenerate the PDF reports, also install:

   ```bash
   python -m pip install lightgbm catboost reportlab pypdf
   ```

---

## 2. Running the Frontend (Dashboard & Risk Explorer)

`final_csv/validation_T2h.csv`, `results/xgboost/model.joblib`, and `site/data/*.json` are included in the repository, so the frontend works immediately after cloning and completing Section 1.

With the virtual environment activated (`.venv`), start the local web server from the repository root:

```bash
python site/serve.py
```

*(If you haven't activated the virtual environment, run `.venv/bin/python site/serve.py` directly.)*

Open **http://127.0.0.1:8766/** in your browser (if a local service is already bound to port `8766`, open the URL directly). This serves all 10 routes (`/`, `/protocol`, `/additional`, `/models`, `/features`, `/interpretation`, `/errors`, `/explorer`, `/test`, `/method`) and the live **Risk Explorer** (Historical replay + Hypothetical flight) backed by `results/xgboost/model.joblib`.

To rebuild the frontend JSON files in `site/data/` from `results/`, `project_analysis/`, and full development CSVs (requires `final_csv/train_T2h.csv` from Section 3):

```bash
python site/build_site_data.py
python site/feature_studies.py   # optional: regenerates ablation, SHAP, and PD data in site/data/studies.json
```

See [`site/README.md`](site/README.md) for frontend details.

---

## 3. Data Pipeline & Shared Preprocessing

`final_csv/validation_T2h.csv` and `final_csv/test_T2h.csv` are committed in `final_csv/`. Because `final_csv/train_T2h.csv` (118 MiB) exceeds GitHub's 100 MiB file limit, it is not committed; you can download the full dataset from the [IIITB SharePoint dataset folder](https://iiitbac-my.sharepoint.com/my?id=%2Fpersonal%2Fharshith%5Fraj%5Fiiitb%5Fac%5Fin%2FDocuments%2Fdata%2Dml&ga=1) and place the files in `final_csv/`, or regenerate `train_T2h.csv` (and `*_T6h.csv`) from raw sources via:

```bash
python pipeline/bts.py
python pipeline/iem.py
python build_features.py
```

Verify the chronological folds and development exports (`train_T2h.csv` and `validation_T2h.csv`):

```bash
python preprocessing.py
```

- **Inputs:** All models share the same **35 predictors** (`7` schedule/calendar, `3` route/carrier, `20` T−2h weather & missingness indicators, `5` rolling 60-min airport activity/demand features), documented in [`COLUMN_AUDIT.md`](COLUMN_AUDIT.md).
- **Splits:** Expanding chronological folds (`1`–`2` for tuning with seed `11`; `3`–`4` for reported evaluation with seeds `11, 23, 42`), separated by a 1-day gap (`GAP_DAYS = 1`). All encoders, top-20 destination grouping, imputers, scalers, and PCA are fitted strictly inside each training fold via `preprocessing.model_pipeline()`.
- **Holdout:** `final_csv/test_T2h.csv` (Dec 1–31, 2025) is reserved strictly for one-time frozen evaluation.

---

## 4. Models

All 11 benchmark scripts live in `models/` and write standardized artifacts (`tuning.csv`, `evaluation.csv`, `predictions.parquet`, `settings.json`, `model.joblib`, plus model-specific curves/importances) into `results/<model>/`.

| Model Key | Script | Preprocessing (`preprocessing.py`) |
|---|---|---|
| `majority` | [`models/majority.py`](models/majority.py) | Training-fold class prior baseline |
| `decision_tree` | [`models/decision_tree.py`](models/decision_tree.py) | Top-20 `Dest` + `Other`, one-hot categories, median imputation |
| `random_forest` | [`models/random_forest.py`](models/random_forest.py) | Same one-hot + median imputation |
| `logistic_regression` | [`models/logistic_regression.py`](models/logistic_regression.py) | Same one-hot + median imputation + `StandardScaler` |
| `pca_logistic_regression` | [`models/pca_logistic_regression.py`](models/pca_logistic_regression.py) | `onehot_scaled` + `PCA(0.95)` |
| `adaboost` | [`models/adaboost.py`](models/adaboost.py) | Same one-hot + median imputation |
| `gradient_boosting` | [`models/train_gradient_boosting.py`](models/train_gradient_boosting.py) | Same one-hot + median imputation |
| `histgb` | [`models/train_histgb.py`](models/train_histgb.py) | `OrdinalEncoder` (`max_categories=254`), native numeric NaNs |
| `xgboost` | [`models/train_xgboost.py`](models/train_xgboost.py) | Fold-local pandas `Categorical` (`enable_categorical=True`) |
| `lightgbm` | [`models/train_lightgbm.py`](models/train_lightgbm.py) | Fold-local pandas `Categorical` |
| `catboost` | [`models/train_catboost.py`](models/train_catboost.py) | String categories with `"__MISSING__"` token, native NaNs |

Run any model from the repository root (supplying an empty `--out` directory), for example:

```bash
python models/decision_tree.py --out results/decision_tree
python models/train_xgboost.py --out results/xgboost
```

---

## 5. Analysis, Final Scoring & Reports

Scripts in `project_analysis/` compute cross-model metrics, efficiency benchmarks, error profiles, and analysis figures from `results/`:

```bash
python project_analysis/analyze.py
python project_analysis/development_evidence.py
python project_analysis/efficiency.py --legacy-python /path/to/sklearn-1.6.1/bin/python
python project_analysis/evidence_figures.py
```

- `--legacy-python` is only needed for `efficiency.py` and `final_score.py` when loading the four pipelines saved under `scikit-learn==1.6.1` (`decision_tree`, `random_forest`, `logistic_regression`, `pca_logistic_regression`); the remaining seven pipelines run under `scikit-learn==1.9.1`.
- `project_analysis/final_score.py` is locked against duplicate December scoring by `project_analysis/december_freeze.json`. See [`project_analysis/README.md`](project_analysis/README.md) for details.

---

## 6. Repository Layout

```text
├── pipeline/            # BTS and IEM data downloaders
├── build_features.py    # Builds T-2h / T-6h CSVs in final_csv/
├── preprocessing.py     # Shared 35-feature contract, chronological folds & pipelines
├── COLUMN_AUDIT.md      # Definitions and checkpoint status for all 35 inputs
├── models/              # Training, tuning (folds 1-2), and eval (folds 3-4) scripts
├── results/             # Saved tuning/eval CSVs, predictions.parquet, settings.json, model.joblib
├── project_analysis/    # Cross-model evaluation, efficiency, error analysis & PDF reports
└── site/                # Local web dashboard and XGBoost Risk Explorer
```

## 7. Data Sources

- **Dataset mirror (CSV exports):** [IIITB SharePoint (`data-ml`)](https://iiitbac-my.sharepoint.com/my?id=%2Fpersonal%2Fharshith%5Fraj%5Fiiitb%5Fac%5Fin%2FDocuments%2Fdata%2Dml&ga=1)
- **Flight data:** [BTS Reporting Carrier On-Time Performance](https://www.transtats.bts.gov) (US Government Works).
- **Weather observations:** [Iowa Environmental Mesonet (IEM) ASOS](https://mesonet.agron.iastate.edu).
- **Airport time zones:** `airportsdata` Python package (MIT license).
