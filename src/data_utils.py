"""
Data loading, preprocessing, and splitting utilities.
"""
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from .config import DATASETS, FEATURE_TYPES, SPLIT_RATIOS, MAX_TRAIN_SAMPLES, PORTO_SAMPLE_FRACTION


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

ADULT_COLUMNS = [
    'age', 'workclass', 'fnlwgt', 'education', 'education_num',
    'marital_status', 'occupation', 'relationship', 'race', 'sex',
    'capital_gain', 'capital_loss', 'hours_per_week', 'native_country', 'income',
]


@lru_cache(maxsize=None)
def _load_dataset_cached(name: str, sample_fraction: Optional[float], random_state: int) -> pd.DataFrame:
    """Load and clean dataset once, then cache in memory for repeated calls."""
    cfg = DATASETS[name]

    if name == 'adult':
        df = pd.read_csv(
            cfg['path'], header=None, names=ADULT_COLUMNS,
            skipinitialspace=True, na_values='?',
        )
        df['income'] = (df['income'].str.strip().str.rstrip('.')).map(
            {'<=50K': 0, '>50K': 1}
        )
    elif name == 'porto_seguro':
        if sample_fraction is None:
            raise ValueError("For 'porto_seguro', you must provide sample_fraction (0 < sample_fraction <= 1).")
        if not (0 < sample_fraction <= 1):
            raise ValueError("sample_fraction must be in (0, 1].")

        if sample_fraction < 1:
            rng = np.random.default_rng(random_state)
            df = pd.read_csv(
                cfg['path'],
                skiprows=lambda i: i > 0 and rng.random() > sample_fraction,
            )
        else:
            df = pd.read_csv(cfg['path'])

        df.drop(columns=['id'], inplace=True)
        df.replace(-1, np.nan, inplace=True)
        _fill_porto_feature_types(df)
    elif name == 'california_housing':
        df = pd.read_csv(cfg['path'])
    else:
        raise ValueError(f"Unknown dataset: {name}")

    return df


def load_dataset(name: str, sample_fraction: Optional[float] = None, random_state: int = 42) -> pd.DataFrame:
    """Load a raw dataset by name and return a defensive copy.

    Notes:
    - 'porto_seguro' always uses a fixed 5% sample due to dataset size.
    - For other datasets, sample_fraction is ignored.
    """
    if name == 'porto_seguro':
        sample_fraction = PORTO_SAMPLE_FRACTION
    else:
        sample_fraction = None
    return _load_dataset_cached(name, sample_fraction, random_state).copy(deep=True)


def _fill_porto_feature_types(df: pd.DataFrame):
    """Infer feature types for Porto Seguro from column name suffixes."""
    cats, bins, nums = [], [], []
    for c in df.columns:
        if c == 'target':
            continue
        if c.endswith('_cat'):
            cats.append(c)
        elif c.endswith('_bin'):
            bins.append(c)
        else:
            nums.append(c)
    FEATURE_TYPES['porto_seguro']['categorical'] = cats
    FEATURE_TYPES['porto_seguro']['binary'] = bins
    FEATURE_TYPES['porto_seguro']['numerical'] = nums


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

def split_data(df, target_col, seed, ratios=SPLIT_RATIOS):
    """60/20/20 stratified (classification) or random (regression) split."""
    train_r, val_r, test_r = ratios
    X = df.drop(columns=[target_col])
    y = df[target_col].values

    stratify = y if np.issubdtype(y.dtype, np.integer) else None

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=val_r + test_r, random_state=seed, stratify=stratify,
    )
    rel_test = test_r / (val_r + test_r)
    strat_tmp = y_tmp if stratify is not None else None
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=rel_test, random_state=seed, stratify=strat_tmp,
    )

    # Optional fast mode: cap train size for faster local iteration.
    if MAX_TRAIN_SAMPLES is not None and len(X_train) > MAX_TRAIN_SAMPLES:
        strat_train = y_train if stratify is not None else None
        X_train, _, y_train, _ = train_test_split(
            X_train,
            y_train,
            train_size=MAX_TRAIN_SAMPLES,
            random_state=seed,
            stratify=strat_train,
        )

    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------------------------------------------------------
# Preprocessing pipelines
# ---------------------------------------------------------------------------

def get_feature_lists(dataset_name):
    """Return (numerical_cols, categorical_cols) for a dataset."""
    ft = FEATURE_TYPES[dataset_name]
    num_cols = list(ft.get('numerical', []))
    cat_cols = list(ft.get('categorical', []))
    bin_cols = list(ft.get('binary', []))
    return num_cols, cat_cols, bin_cols


def preprocess_for_tree(X_train, X_val, X_test, dataset_name):
    """Preprocess for tree-based models.

    - Categorical columns are ordinal-encoded from train split only.
    - Missing / unseen categories are mapped to -1.
    - Numerical/binary columns are median-imputed to keep RandomForest compatible.
    """
    num_cols, cat_cols, bin_cols = get_feature_lists(dataset_name)

    encoders = {}
    dfs = {'train': X_train.copy(), 'val': X_val.copy(), 'test': X_test.copy()}

    for col in cat_cols:
        train_vals = dfs['train'][col].dropna().astype(str).unique().tolist()
        mapping = {v: i for i, v in enumerate(train_vals)}
        for split in dfs:
            encoded = dfs[split][col].astype(str).where(dfs[split][col].notna()).map(mapping)
            dfs[split][col] = encoded.fillna(-1).astype(np.int32)
        encoders[col] = mapping

    all_num = num_cols + bin_cols
    if all_num:
        num_imputer = SimpleImputer(strategy='median')
        dfs['train'][all_num] = num_imputer.fit_transform(dfs['train'][all_num])
        for split in ('val', 'test'):
            dfs[split][all_num] = num_imputer.transform(dfs[split][all_num])

    return dfs['train'], dfs['val'], dfs['test'], encoders


def preprocess_for_linear(X_train, X_val, X_test, dataset_name):
    """Preprocess for linear models: impute + scale numerical, one-hot categoricals."""
    num_cols, cat_cols, bin_cols = get_feature_lists(dataset_name)
    all_num = num_cols + bin_cols

    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
    ])

    transformers = []
    if all_num:
        transformers.append(('num', num_pipe, all_num))
    if cat_cols:
        transformers.append(('cat', cat_pipe, cat_cols))

    ct = ColumnTransformer(transformers, remainder='drop')
    X_tr = ct.fit_transform(X_train)
    X_v = ct.transform(X_val)
    X_te = ct.transform(X_test)
    return X_tr, X_v, X_te, ct


def preprocess_for_dl(X_train, X_val, X_test, dataset_name):
    """Preprocess for deep learning: scale numerical, label-encode categoricals, impute."""
    num_cols, cat_cols, bin_cols = get_feature_lists(dataset_name)

    dfs = {'train': X_train.copy(), 'val': X_val.copy(), 'test': X_test.copy()}

    # Impute and scale numerical
    all_num = num_cols + bin_cols
    if all_num:
        imputer = SimpleImputer(strategy='median')
        scaler = StandardScaler()
        dfs['train'][all_num] = scaler.fit_transform(
            imputer.fit_transform(dfs['train'][all_num])
        )
        for split in ['val', 'test']:
            dfs[split][all_num] = scaler.transform(
                imputer.transform(dfs[split][all_num])
            )

    # Ordinal-encode categoricals with 0 reserved for missing/unseen.
    encoders = {}
    for col in cat_cols:
        train_vals = dfs['train'][col].dropna().astype(str).unique().tolist()
        mapping = {v: i + 1 for i, v in enumerate(train_vals)}
        for split in dfs:
            encoded = dfs[split][col].astype(str).where(dfs[split][col].notna()).map(mapping)
            dfs[split][col] = encoded.fillna(0).astype(np.int64)
        encoders[col] = mapping

    return dfs['train'], dfs['val'], dfs['test'], encoders


def get_num_cat_indices(dataset_name, columns):
    """Return indices of numerical and categorical columns in a DataFrame."""
    num_cols, cat_cols, bin_cols = get_feature_lists(dataset_name)
    col_list = list(columns)
    num_idx = [col_list.index(c) for c in (num_cols + bin_cols) if c in col_list]
    cat_idx = [col_list.index(c) for c in cat_cols if c in col_list]
    return num_idx, cat_idx


def get_cat_dims(X_train, cat_cols):
    """Return the number of unique categories per categorical column (for embeddings)."""
    dims = []
    for col in cat_cols:
        if len(X_train) == 0:
            dims.append(1)
            continue
        max_idx = int(pd.to_numeric(X_train[col], errors='coerce').fillna(0).max())
        dims.append(max(max_idx + 1, 1))
    return dims
