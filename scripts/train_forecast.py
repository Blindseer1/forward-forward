"""Building electricity forecasting (BDG2): k-NN vs Forward-Forward.

    python scripts/train_forecast.py                         # 1 h and 24 h ahead
    python scripts/train_forecast.py --horizons 24 --models ff
    python scripts/train_forecast.py --building Hog_office_Shawna

Protocol for each horizon:
  chronological split 70 / 15 / 15 -> hyper-parameters chosen on validation ->
  refit on train+validation -> test scored once. By default both models predict the
  change from the last reading (--target delta); --target level predicts kWh directly. Naive baselines (last value,
  same hour yesterday, same hour last week) are reported for reference.
Results go to results/forecast_<building>.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import Timer, get_device, save_results, set_seed  # noqa: E402
from forecast_data import chrono_split, load_series, make_windows, regression_metrics  # noqa: E402
from models.forward_forward import FFRegressor  # noqa: E402
from models.knn import tune_and_fit_knn  # noqa: E402

TEMPERATURES = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]


def fmt(m: dict) -> str:
    return "MAE={mae:.2f}  RMSE={rmse:.2f}  MAPE={mape:.2f}%  R2={r2:.3f}".format(**m)


def run_horizon(s, h: int, a, dev) -> list[dict]:
    X, Y, origins, names = make_windows(s, h)
    tr, va, te = chrono_split(len(X), a.val_frac, a.test_frac)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Xs = (X - mu) / sd
    idx = s.index
    print(f"\n##### horizon = {h} h  |  {len(X)} windows, {X.shape[1]} features  |  "
          f"train {idx[origins[tr][0]].date()}..{idx[origins[tr][-1]].date()}, "
          f"val ..{idx[origins[va][-1]].date()}, test ..{idx[origins[te][-1]].date()}")
    y_te = Y[te]
    yv = s.to_numpy()
    # target: the level y[t+h], or the change y[t+h] - y[t] (prediction = y[t] + change)
    anchor = X[:, 0] if a.target == "delta" else np.zeros(len(X))
    T_ = Y - anchor
    out = []

    # naive baselines, all computed from information available at the origin
    o = origins[te]
    for name, pred in [("naive_last_value", yv[o]),
                       ("naive_same_hour_yesterday", yv[o + h - 24 * int(np.ceil(h / 24))]),
                       ("naive_same_hour_last_week", yv[o + h - 168])]:
        m = regression_metrics(y_te, pred)
        print(f"  {name:<28} {fmt(m)}")
        out.append({"model": name, "horizon": h, **m})

    if "knn" in a.models:
        print("\n=== k-NN regression ===")
        with Timer() as t:
            knn, best, grid = tune_and_fit_knn(Xs[tr], T_[tr], Xs[va], T_[va], verbose=a.verbose)
            m = regression_metrics(y_te, anchor[te] + knn.predict(Xs[te]))
        print(f"  best {best}\n  TEST {fmt(m)}  ({t.seconds:.1f}s)")
        out.append({"model": "knn", "horizon": h, "target": a.target, **m, **{f"best_{k}": v for k, v in best.items()},
                    "seconds": round(t.seconds, 1)})

    if "ff" in a.models:
        print("\n=== Forward-Forward (binned regression) ===")
        kw = dict(n_bins=a.ff_bins, hidden=tuple(a.ff_hidden), device=dev, lr=a.ff_lr,
                  threshold=a.ff_threshold, layer_epochs=a.ff_epochs,
                  label_scale=a.ff_label_scale, seed=a.seed)
        with Timer() as t:
            ff = FFRegressor(X.shape[1], **kw).fit(Xs[tr], T_[tr])
            g_val = ff.goodness(Xs[va])
            options = [("argmax", None)] + [("soft", T) for T in TEMPERATURES]
            scores = [(regression_metrics(Y[va], anchor[va] + ff.decode(g_val, mode, T or 1.0))["mae"],
                       mode, T) for mode, T in options]
            val_mae, mode, T = min(scores, key=lambda r: r[0])
            print(f"  decoding chosen on validation: {mode} T={T}  val_MAE={val_mae:.2f}  "
                  f"val_bin_acc={ff.bin_accuracy(g_val, T_[va]):.3f}")
            trva = slice(0, va.stop)  # refit on train + validation
            ff = FFRegressor(X.shape[1], **kw).fit(Xs[trva], T_[trva])
            g_te = ff.goodness(Xs[te])
            m = regression_metrics(y_te, anchor[te] + ff.decode(g_te, mode, T or 1.0))
        bin_acc = ff.bin_accuracy(g_te, T_[te])
        print(f"  TEST {fmt(m)}  bin_acc={bin_acc:.3f}  ({t.seconds:.1f}s)")
        out.append({"model": "forward_forward", "horizon": h, "target": a.target, **m,
                    "test_bin_acc": bin_acc, "decoding": mode, "temperature": T,
                    "val_mae": val_mae, "n_bins": a.ff_bins, "hidden": a.ff_hidden,
                    "layer_epochs": a.ff_epochs, "lr": a.ff_lr, "threshold": a.ff_threshold,
                    "seconds": round(t.seconds, 1)})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--building", default="Hog_office_Shawnna")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 24])
    p.add_argument("--models", nargs="+", default=["knn", "ff"], choices=["knn", "ff"])
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--target", choices=["delta", "level"], default="delta",
                   help="predict the change from the last reading (delta) or the raw level")
    p.add_argument("--ff-bins", type=int, default=20)
    p.add_argument("--ff-hidden", type=int, nargs="+", default=[500, 500])
    p.add_argument("--ff-epochs", type=int, default=1000, help="full-batch epochs per FF layer")
    p.add_argument("--ff-label-scale", type=float, default=None,
                   help="value of the one-hot label entries (default: max |x| of training data)")
    p.add_argument("--ff-lr", type=float, default=0.03)
    p.add_argument("--ff-threshold", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--verbose", action="store_true", help="print the full k-NN grid")
    a = p.parse_args()

    set_seed(a.seed)
    dev = get_device(a.device)
    s = load_series(a.building)
    print(f"{a.building}: {len(s)} hourly readings {s.index[0]} -> {s.index[-1]}, device={dev}")
    results = []
    for h in a.horizons:
        results += run_horizon(s, h, a, dev)

    save_results(f"forecast_{a.building}.json", {
        "task": "electricity_forecasting", "dataset": "BDG2", "building": a.building,
        "unit": "kWh", "seed": a.seed, "target": a.target, "split": "chronological 70/15/15 (train/val/test)",
        "results": results,
    })


if __name__ == "__main__":
    main()
