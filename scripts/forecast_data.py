"""Supervised windows for hourly building-load forecasting (BDG2).

For a forecast origin t (the last observed hour) and horizon h, the target is
y[t + h]. Features:
  * lags y[t], y[t-1], ..., y[t-23]                     (last 24 hours)
  * y[t + h - 24k] for k = 1..7 with t + h - 24k <= t   (same hour on previous days)
  * calendar of the target hour: hour, day-of-week and day-of-year as sin/cos, weekend flag
The split is chronological (no shuffling, no leakage), and scaling uses training statistics only.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from common import DATASETS_DIR


def load_series(building: str) -> pd.Series:
    path = DATASETS_DIR / "bdg2" / f"{building}_electricity.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `python scripts/download_datasets.py bdg2`")
    s = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp")["kwh"]
    return s.asfreq("h").interpolate(limit=3)


def make_windows(s: pd.Series, horizon: int):
    y = s.to_numpy(dtype=np.float64)
    ts = s.index
    day_lags = [24 * k - horizon for k in range(math.ceil(horizon / 24), 8) if 24 * k - horizon >= 0]
    day_lags = [L for L in day_lags if L > 23]  # 0..23 are already in the recent lags
    max_lag = max([23, *day_lags])
    feats, targets, origins, names = [], [], [], []
    names = [f"lag_{L}" for L in range(24)] + [f"lag_{L}" for L in day_lags] + \
            ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "weekend"]
    for t in range(max_lag, len(y) - horizon):
        tgt_time = ts[t + horizon]
        lags = [y[t - L] for L in range(24)] + [y[t - L] for L in day_lags]
        cal = [math.sin(2 * math.pi * tgt_time.hour / 24), math.cos(2 * math.pi * tgt_time.hour / 24),
               math.sin(2 * math.pi * tgt_time.dayofweek / 7), math.cos(2 * math.pi * tgt_time.dayofweek / 7),
               math.sin(2 * math.pi * tgt_time.dayofyear / 365.25),
               math.cos(2 * math.pi * tgt_time.dayofyear / 365.25),
               float(tgt_time.dayofweek >= 5)]
        feats.append(lags + cal)
        targets.append(y[t + horizon])
        origins.append(t)
    X, Y = np.array(feats), np.array(targets)
    ok = ~np.isnan(X).any(1) & ~np.isnan(Y)
    return X[ok], Y[ok], np.array(origins)[ok], names


def chrono_split(n: int, val_frac: float = 0.15, test_frac: float = 0.15):
    a, b = int(n * (1 - val_frac - test_frac)), int(n * (1 - test_frac))
    return slice(0, a), slice(a, b), slice(b, n)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    return {"mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt((err ** 2).mean())),
            "mape": float((np.abs(err) / np.abs(y_true)).mean() * 100),
            "r2": float(1 - (err ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum())}
