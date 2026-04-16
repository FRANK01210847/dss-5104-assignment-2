"""
Configuration for DSS5104 Deep Learning for Tabular Data experiments.
"""
import os


def _get_env_int(name: str, default: int) -> int:
    """Read a positive integer from environment, fallback to default on invalid values."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
        return value if value > 0 else default
    except ValueError:
        return default


def _get_env_float(name: str, default: float) -> float:
    """Read a float from environment, fallback to default on invalid values."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')

RANDOM_SEEDS = [42, 123, 456]
FAST_MODE = os.getenv('DSS_FAST_MODE', '0').lower() in {'1', 'true', 'yes'}
N_OPTUNA_TRIALS = _get_env_int('DSS_OPTUNA_TRIALS', 10 if FAST_MODE else 30)
SPLIT_RATIOS = (0.6, 0.2, 0.2)  # train / val / test
MAX_TRAIN_SAMPLES = _get_env_int('DSS_MAX_TRAIN_SAMPLES', 0)
if MAX_TRAIN_SAMPLES <= 0:
    MAX_TRAIN_SAMPLES = None

# Porto Seguro is large; enforce a fixed 5% sample for all runs.
PORTO_SAMPLE_FRACTION = 0.05

DATASETS = {
    'california_housing': {
        'path': os.path.join(DATA_DIR, 'california_housing.csv'),
        'task': 'regression',
        'target': 'target',
        'description': 'California Housing (regression, ~20K rows, continuous features)',
    },
    'adult': {
        'path': os.path.join(DATA_DIR, 'adult.csv'),
        'task': 'classification',
        'target': 'income',
        'description': 'Adult Income (classification, ~32K rows, mixed features)',
    },
    'porto_seguro': {
        'path': os.path.join(DATA_DIR, 'porto_seguro.csv'),
        'task': 'classification',
        'target': 'target',
        'description': 'Porto Seguro Safe Driver (classification, ~595K rows, missing values)',
    },
}

# Column type definitions for each dataset
FEATURE_TYPES = {
    'california_housing': {
        'numerical': ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms',
                       'Population', 'AveOccup', 'Latitude', 'Longitude'],
        'categorical': [],
    },
    'adult': {
        'numerical': ['age', 'fnlwgt', 'education_num', 'capital_gain',
                       'capital_loss', 'hours_per_week'],
        'categorical': ['workclass', 'education', 'marital_status', 'occupation',
                         'relationship', 'race', 'sex', 'native_country'],
    },
    'porto_seguro': {
        'numerical': [],   # filled dynamically in data_utils
        'categorical': [], # filled dynamically in data_utils
        'binary': [],      # filled dynamically in data_utils
    },
}

# Methods
CLASSICAL_METHODS = ['xgboost', 'random_forest', 'linear']
DL_METHODS = ['tabnet', 'ft_transformer']
ALL_METHODS = CLASSICAL_METHODS + DL_METHODS
