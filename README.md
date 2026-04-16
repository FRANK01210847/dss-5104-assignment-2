# DSS5104 — Deep Learning for Tabular Data

A rigorous empirical comparison of deep learning methods vs. classical baselines on tabular data prediction tasks.

## Methods

| Category | Method |
|----------|--------|
| **Deep Learning** | TabNet, FT-Transformer |
| **Classical** | XGBoost, Random Forest, Logistic/Ridge Regression |

## Datasets

| Dataset | Task | Rows | Key Properties |
|---------|------|------|----------------|
| California Housing | Regression | ~20K | Continuous features |
| Adult Income | Classification | ~32K | Mixed types, missing values |
| Porto Seguro Safe Driver | Classification | ~595K | Heavy missingness, categorical features, class imbalance |

## Project Structure

```
dss5104/
├── data/                          # Raw datasets
│   ├── california_housing.csv
│   ├── adult.csv
│   └── porto_seguro.csv           # Porto Seguro
├── src/                           # Shared utilities
│   ├── config.py                  # Configuration, hyperparameter spaces
│   ├── data_utils.py              # Data loading, preprocessing, splitting
│   └── evaluation.py              # Metrics, timing, results collection
├── notebooks/
│   └── main.ipynb                 # End-to-end EDA, training, and analysis
├── results/                       # JSON result files
├── figures/                       # Generated plots
├── requirements.txt
└── README.md
```

## Experimental Protocol

- **Data splits**: Fixed 60/20/20 (train/val/test), same splits for all methods
- **Random seeds**: 3 seeds (42, 123, 456); results reported as mean ± std
- **Hyperparameter tuning**: Optuna with 30 trials per method (equal budget)
- **Evaluation metrics**:
  - Classification: Accuracy, AUC-ROC, F1-score
  - Regression: RMSE, MAE, R²
- **Inference cost**: Prediction latency per sample, model size

## Setup & Reproduction

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Data

The following datasets should be placed in the `data/` folder:
- `california_housing.csv` — from `sklearn.datasets.fetch_california_housing`
- `adult.csv` — UCI Adult Income dataset (no header)
- `porto_seguro.csv` — Porto Seguro Safe Driver Prediction (from Kaggle)

Porto Seguro is loaded with a fixed 5% sample in the current implementation to
keep experiments tractable on local machines.

### 3. Run notebook

```bash
cd notebooks
jupyter notebook
```

Run `main.ipynb` from top to bottom.

### Optional fast mode (recommended for local Mac iteration)

Use environment variables to reduce tuning/training cost when you only need a quick end-to-end check:

```bash
export DSS_FAST_MODE=1
export DSS_OPTUNA_TRIALS=10
export DSS_MAX_TRAIN_SAMPLES=120000
```

Notes:
- Defaults are unchanged if you do not set these variables.
- `DSS_MAX_TRAIN_SAMPLES` only downsamples the train split for faster debugging; validation/test remain full.

### Final report runs (teacher rubric)

Use full settings for reported results:

```bash
unset DSS_FAST_MODE
unset DSS_OPTUNA_TRIALS
unset DSS_MAX_TRAIN_SAMPLES
```

This keeps the notebook at the full protocol (30 Optuna trials, 3 seeds, 60/20/20 split).

## Key References

- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS.
- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). *Revisiting deep learning models for tabular data.* NeurIPS.
- Arik, S. Ö., & Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning.* AAAI.
