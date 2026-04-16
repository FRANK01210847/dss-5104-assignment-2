# DSS5104 - Deep Learning for Tabular Data

Reproducible empirical comparison of deep learning and classical methods for tabular prediction.

## Methods

| Category | Method |
|----------|--------|
| Deep Learning | TabNet, FT-Transformer |
| Classical | XGBoost, Random Forest, Logistic/Ridge Regression |

## Datasets

| Dataset | Task | Rows | Key Properties |
|---------|------|------|----------------|
| California Housing | Regression | ~20K | Continuous features |
| Adult Income | Classification | ~32K | Mixed numerical/categorical features, missing values |
| Porto Seguro Safe Driver | Classification | ~595K (original) | Heavy missingness, strong class imbalance |

## Experimental Protocol

- Data split: fixed 60/20/20 train/validation/test for all methods.
- Seeds: 3 random seeds (42, 123, 456), reported as mean +- std.
- Tuning budget: Optuna with equal budget per method (default 30 trials).
- Metrics:
  - Classification: Accuracy, AUC-ROC, F1
  - Regression: RMSE, MAE, R2
- Additional comparison dimensions: inference latency, model size, preprocessing effort, seed sensitivity, feature-importance consistency.

## Project Structure

```text
dss5104/
|- data/
|  |- california_housing.csv
|  |- adult.csv
|  `- porto_seguro.csv
|- src/
|  |- config.py
|  |- data_utils.py
|  `- evaluation.py
|- notebooks/
|  |- final_version.ipynb   # main notebook for final report
|  |- final_version.html    # exported HTML view
|  `- test_version.ipynb    # optional development notebook
|- results/
|- figures/
|- requirements.txt
`- README.md
```

## Setup

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Pull Git LFS file (Porto Seguro)

`data/porto_seguro.csv` is tracked with Git LFS.

```bash
git lfs install
git lfs pull
```

### 3) Data files expected in `data/`

- `california_housing.csv`
- `adult.csv`
- `porto_seguro.csv`

Note: Porto Seguro is intentionally loaded as a fixed 5% sample in code for feasible local runtime.

## Run Experiments

```bash
cd notebooks
jupyter notebook
```

Run `final_version.ipynb` from top to bottom.

## Runtime Modes

### Full run (for final report)

```bash
unset DSS_FAST_MODE
unset DSS_OPTUNA_TRIALS
unset DSS_MAX_TRAIN_SAMPLES
```

### Optional fast run (for debugging only)

```bash
export DSS_FAST_MODE=1
export DSS_OPTUNA_TRIALS=10
export DSS_MAX_TRAIN_SAMPLES=120000
```

With full settings and Porto 5% sampling, total runtime can still be around 5 hours on a local machine.

## Outputs

- `results/classical_results.json`
- `results/dl_results.json`
- `results/performance_summary.csv`
- `results/all_feature_importances.json`
- figures exported to `figures/`

## References

- Grinsztajn, L., Oyallon, E., and Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? NeurIPS.
- Gorishniy, Y., Rubachev, I., Khrulkov, V., and Babenko, A. (2021). Revisiting deep learning models for tabular data. NeurIPS.
- Arik, S. O., and Pfister, T. (2021). TabNet: Attentive Interpretable Tabular Learning. AAAI.
