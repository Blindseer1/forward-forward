"""k-NN regression for forecasting.

Same protocol as knn/knn_baseline.py on main: grid-search k / weights / metric on a
validation split, then refit on train+validation with the best setting and score the
test set once. Uses KNeighborsRegressor instead of KNeighborsClassifier and selects on
validation MAE instead of accuracy.
"""

from __future__ import annotations

import itertools

import numpy as np
from sklearn.neighbors import KNeighborsRegressor

K_VALUES = [1, 3, 5, 11, 21, 41, 81, 161]
WEIGHTS = ["uniform", "distance"]
METRICS = ["euclidean", "manhattan", "cosine"]


def tune_and_fit_knn(x_tr, y_tr, x_val, y_val, verbose: bool = True):
    """Return (fitted model on train+val, best params, grid results)."""
    grid, best = [], None
    for k, w, m in itertools.product(K_VALUES, WEIGHTS, METRICS):
        knn = KNeighborsRegressor(n_neighbors=k, weights=w, metric=m, algorithm="brute", n_jobs=-1)
        mae = float(np.abs(knn.fit(x_tr, y_tr).predict(x_val) - y_val).mean())
        grid.append({"k": k, "weights": w, "metric": m, "val_mae": mae})
        if verbose:
            print(f"  k={k:<3} weights={w:<8} metric={m:<9} val_MAE={mae:.3f}")
        if best is None or mae < best["val_mae"]:
            best = grid[-1]
    if verbose:
        print("  best on validation:", best)
    knn = KNeighborsRegressor(n_neighbors=best["k"], weights=best["weights"], metric=best["metric"],
                              algorithm="brute", n_jobs=-1)
    knn.fit(np.concatenate([x_tr, x_val]), np.concatenate([y_tr, y_val]))
    return knn, best, grid
