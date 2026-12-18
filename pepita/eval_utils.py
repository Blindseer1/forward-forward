"""
Shared evaluation helpers, so every method writes results in the same CSV layout.

    from eval_utils import save_results_csv
    save_results_csv('results', 'forward_forward', 'bird', seed, y_true, y_pred,
                     extra={'epochs': 50, 'sec_per_epoch': 12.3})

Writes results/<method>_<dataset>_seed<seed>.csv with the columns
    method, dataset, seed, test_acc, test_balanced_acc, test_macro_f1, <extra...>
(accuracy values are fractions in [0, 1], like knn_baseline.py).
"""
import csv
import os

import numpy as np


def final_metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        'test_acc': float(accuracy_score(y_true, y_pred)),
        'test_balanced_acc': float(balanced_accuracy_score(y_true, y_pred)),
        'test_macro_f1': float(f1_score(y_true, y_pred, average='macro')),
    }


def save_results_csv(out_dir, method, dataset, seed, y_true, y_pred, extra=None):
    row = {'method': method, 'dataset': dataset, 'seed': seed}
    row.update(final_metrics(y_true, y_pred))
    if extra:
        row.update(extra)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, '{}_{}_seed{}.csv'.format(method, dataset, seed))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    print('Saved', path)
    return row
