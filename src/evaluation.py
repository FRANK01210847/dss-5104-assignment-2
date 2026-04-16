"""
Evaluation metrics, inference timing, and results collection.
"""
import time
import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
)
from .config import RESULTS_DIR


def evaluate_classification(y_true, y_pred, y_prob=None):
    """Return dict of classification metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
    }
    if y_prob is not None:
        try:
            metrics['auc_roc'] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics['auc_roc'] = float('nan')
    metrics['f1'] = f1_score(y_true, y_pred, average='binary' if len(set(y_true)) == 2 else 'macro')
    return metrics


def evaluate_regression(y_true, y_pred):
    """Return dict of regression metrics."""
    return {
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'r2': float(r2_score(y_true, y_pred)),
    }


def evaluate(y_true, y_pred, y_prob, task):
    if task == 'classification':
        return evaluate_classification(y_true, y_pred, y_prob)
    else:
        return evaluate_regression(y_true, y_pred)


def measure_inference_time(predict_fn, X, n_repeats=5):
    """Measure average prediction latency in seconds."""
    times = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        predict_fn(X)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
    avg = np.mean(times)
    return {
        'total_time_s': float(avg),
        'time_per_sample_ms': float(avg / len(X) * 1000),
        'samples': len(X),
    }


def get_model_size_mb(model, method_name):
    """Estimate model size in MB."""
    import pickle
    import io
    try:
        buf = io.BytesIO()
        pickle.dump(model, buf)
        return buf.tell() / (1024 * 1024)
    except Exception:
        return float('nan')


class ResultsCollector:
    """Collect and aggregate experiment results across seeds."""

    def __init__(self):
        self.records = []

    def add(self, dataset, method, seed, metrics, inference_info=None, model_size_mb=None):
        rec = {
            'dataset': dataset,
            'method': method,
            'seed': seed,
            **metrics,
        }
        if inference_info:
            rec.update({f'inf_{k}': v for k, v in inference_info.items()})
        if model_size_mb is not None:
            rec['model_size_mb'] = model_size_mb
        self.records.append(rec)

    def to_dataframe(self):
        return pd.DataFrame(self.records)

    def summary(self):
        """Return mean ± std across seeds, grouped by (dataset, method)."""
        df = self.to_dataframe()
        metric_cols = [c for c in df.columns if c not in ('dataset', 'method', 'seed')]
        grouped = df.groupby(['dataset', 'method'])[metric_cols]
        mean = grouped.mean()
        std = grouped.std()
        summary_parts = []
        for col in metric_cols:
            summary_parts.append(
                mean[col].round(4).astype(str) + ' ± ' + std[col].round(4).astype(str)
            )
        summary_df = pd.concat(summary_parts, axis=1)
        summary_df.columns = metric_cols
        return summary_df

    def save(self, filename='results.json'):
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, filename)
        with open(path, 'w') as f:
            json.dump(self.records, f, indent=2, default=str)
        print(f"Results saved to {path}")

    @classmethod
    def load(cls, filename='results.json'):
        path = os.path.join(RESULTS_DIR, filename)
        collector = cls()
        with open(path) as f:
            collector.records = json.load(f)
        return collector
