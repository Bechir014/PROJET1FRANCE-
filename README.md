# Industrial Machine Failure Prediction

A reproducible machine-learning project for predicting machine failure on the
[UCI AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C).
The repository includes data validation, exploratory analysis, leakage-aware
training, experiment tracking, SHAP explanations, a FastAPI service, and tests.

> **Dataset limitation:** AI4I 2020 is synthetic. It reflects industrial
> predictive-maintenance relationships, but results on it do not establish
> performance on real machines or production populations. The reported metrics
> are reproducible holdout results on this synthetic benchmark, not estimates of
> real-world production performance.

## Quick start (Windows PowerShell)

The project targets Python 3.11 or newer. From the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python scripts\download_data.py
python -m predictive_maintenance.eda
python -m predictive_maintenance.train
python -m predictive_maintenance.explain
uvicorn predictive_maintenance.api:app --app-dir src --reload
```

The downloader saves the official UCI CSV as `data/raw/ai4i2020.csv` and
refuses to overwrite a file already at that path. To use a previously obtained
copy, place it there or provide a path with `--data` to the EDA/training
commands. The loader accepts the original UCI CSV headings.

To run tests and lint:

```powershell
python -m pytest
python -m ruff check src tests scripts
```

## Project layout

```text
.
├── data/
│   └── raw/                     # Local source data (not committed)
├── models/                      # Serialized local model (not committed)
├── reports/
│   ├── figures/                 # EDA and SHAP charts (generated)
│   └── metrics/                 # EDA summary and holdout metrics (generated)
├── scripts/
│   └── download_data.py
├── src/predictive_maintenance/
│   ├── api.py                   # FastAPI health and prediction endpoints
│   ├── data.py                  # CSV loading, schema and leakage guards
│   ├── eda.py                   # Statistics and plots
│   ├── explain.py               # SHAP summary visualization
│   ├── metrics.py               # Failure metrics and confusion counts
│   ├── models.py                # Logistic Regression, Random Forest, XGBoost
│   ├── preprocessing.py         # Preprocessing pipeline and split logic
│   └── train.py                 # Model comparison, MLflow, holdout evaluation
└── tests/

```

### Architecture

```mermaid
flowchart LR
    UCI[UCI AI4I CSV] --> Load[Schema validation and leakage exclusion]
    Load --> EDA[EDA statistics and plots]
    Load --> Split[Stratified train / validation / test]
    Split --> Prep[One-hot encoding and numeric scaling]
    Prep --> Models[Logistic Regression / Random Forest / XGBoost]
    Models --> MLflow[MLflow experiment tracking]
    Models --> Select[Validation PR-AUC model selection]
    Select --> Holdout[Single holdout test evaluation]
    Select --> SHAP[SHAP explanation]
    Select --> Artifact[Local joblib model]
    Artifact --> API[FastAPI /health and /predict]
```

## Data and leakage controls

The source includes 10,000 rows and records `UDI`, `Product ID`, five
failure-mode labels, and process measurements. The target is `Machine failure`.
Only `Type`, air temperature, process temperature, rotational speed, torque,
and tool wear are used as model inputs. `UDI`, `Product ID`, `TWF`, `HDF`,
`PWF`, `OSF`, and `RNF` are excluded from model features. The loader validates
the required columns, target values, product types, and missing values.

The split is stratified and reproducible (`random_state=42` by default), with
60% training, 20% validation, and 20% holdout test partitions. Preprocessing
is fitted inside each training pipeline, avoiding statistics leaking across
partitions. Candidate models are selected using validation PR-AUC; the holdout
test set is evaluated only after selection.

EDA creates dimensions, per-column missing-value counts, duplicate count,
target counts/rate, numeric descriptive statistics, correlations, target
distribution, numeric distributions, and a correlation heatmap. Outputs are
written under `reports/`.

## Evaluation and interpretation

XGBoost was selected using validation PR-AUC. On the untouched 2,000-row
holdout partition, the reproducible run with `random_state=42` and a decision
threshold of 0.5 produced:

| Metric | Holdout result |
|---|---:|
| Precision | 0.5385 |
| Recall | 0.8235 |
| F1 | 0.6512 |
| ROC-AUC | 0.9669 |
| PR-AUC | 0.8046 |
| False negatives | 12 |

The confusion matrix is `[[1884, 48], [12, 56]]` in `[[TN, FP], [FN, TP]]`
order. The relatively high recall limits missed failures, while the moderate
precision shows the operational trade-off: 48 false alerts would still need to
be assessed. Threshold selection must therefore be based on maintenance costs
and alert capacity rather than benchmark metrics alone.

The holdout report (`reports/metrics/test_metrics.json`) includes precision,
recall, F1, ROC-AUC, PR-AUC, confusion matrix, and false-negative count. The
decision threshold defaults to 0.5 and can be changed explicitly with
`--threshold`; threshold choice should reflect operational miss costs and
must be validated with domain owners. False negatives are surfaced directly
because a missed failure may be costly.

Training candidates are Logistic Regression and Random Forest. XGBoost is
included when its package imports successfully. MLflow logs each candidate's
parameters and validation metrics to local `mlruns/` by default. Set
`MLFLOW_TRACKING_URI` to select another tracking backend. SHAP produces a
global feature-importance chart from the selected local model. For XGBoost,
the implementation uses the model's native exact SHAP contributions to remain
compatible with current XGBoost model serialization.

![Global SHAP feature importance](reports/figures/shap_summary.png)

## API usage

The service loads `models/best_model.joblib` on startup, or the path set by
`MODEL_PATH`. Start it after training:

```powershell
uvicorn predictive_maintenance.api:app --app-dir src --host 127.0.0.1 --port 8000
```

`GET /health` reports whether a model is loaded. `POST /predict` accepts only
the six approved feature values and returns a binary prediction, estimated
failure probability, and decision threshold. Invalid values or unexpected
fields receive HTTP 422; predictions without a loaded model receive HTTP 503.
Use `PREDICTION_THRESHOLD` to configure the service threshold between 0 and 1.
This local demo has no authentication and is not production-hardened.

Example request:

```json
{
  "type": "M",
  "air_temperature_k": 300.1,
  "process_temperature_k": 310.2,
  "rotational_speed_rpm": 1500,
  "torque_nm": 40.2,
  "tool_wear_min": 100
}
```

## Limitations and future work

- The synthetic dataset is small and its failure labels are generated from
  known mechanisms; real-world validity is not demonstrated.
- Random row splits may not represent temporal or machine-level deployment
  shifts. Evaluate time- and asset-aware validation on suitable real data.
- Calibrate probabilities and choose operating thresholds against actual
  maintenance costs, alert capacity, and failure prevalence.
- Add drift monitoring, model/data versioning, access controls, and deployment
  observability before any production use.
- Investigate temporal signals and domain review using appropriately governed
  operational datasets.

## Dataset citation

Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine
Learning Repository. https://doi.org/10.24432/C5HS5C. Dataset licensed under
CC BY 4.0; retain attribution when redistributing.

