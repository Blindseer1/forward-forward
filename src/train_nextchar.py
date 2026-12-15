"""Train KNN / Backprop NN / Forward-Forward on CLEAR next-character prediction."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_clear import prepare_next_char  # noqa: E402
from models.backprop_nn import CharMLP, train_classifier  # noqa: E402
from models.competitive_ff import CompetitiveFFNet  # noqa: E402


def windows_to_float(x: np.ndarray, vocab_size: int) -> np.ndarray:
    """Scale integer char ids into [0, 1] dense features for KNN / FF."""
    return (x.astype(np.float32) / max(vocab_size - 1, 1)).astype(np.float32)


def windows_to_bow(x: np.ndarray, vocab_size: int) -> np.ndarray:
    """Normalized bag-of-character counts over the context window."""
    bow = np.zeros((len(x), vocab_size), dtype=np.float32)
    for i, row in enumerate(x):
        for idx in row:
            if 0 <= int(idx) < vocab_size:
                bow[i, int(idx)] += 1.0
    bow /= bow.sum(axis=1, keepdims=True) + 1e-6
    return bow


def run_knn(data, k: int = 5, max_train: int = 15_000) -> dict:
    print("\n=== KNN (next-char) ===")
    x = windows_to_float(data["x_train"], data["n_classes"])
    y = data["y_train"]
    if len(x) > max_train:
        idx = np.random.default_rng(0).choice(len(x), size=max_train, replace=False)
        x, y = x[idx], y[idx]
    x_te = windows_to_float(data["x_test"], data["n_classes"])

    scaler = StandardScaler()
    x = scaler.fit_transform(x)
    x_te = scaler.transform(x_te)

    t0 = time.time()
    clf = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    clf.fit(x, y)
    # evaluate on a subset for speed
    te_n = min(5000, len(x_te))
    pred = clf.predict(x_te[:te_n])
    acc = accuracy_score(data["y_test"][:te_n], pred)
    elapsed = time.time() - t0
    print(f"  accuracy@{te_n}={acc:.4f}  time={elapsed:.1f}s")
    return {
        "model": "knn",
        "accuracy": float(acc),
        "seconds": elapsed,
        "k": k,
        "train_subset": int(len(x)),
        "eval_subset": int(te_n),
    }


def run_backprop(data, epochs: int = 8, device: torch.device | None = None) -> dict:
    print("\n=== Backprop NN (next-char) ===")
    device = device or torch.device("cpu")
    x_tr = torch.from_numpy(data["x_train"]).long()
    y_tr = torch.from_numpy(data["y_train"]).long()
    x_te = torch.from_numpy(data["x_test"]).long()
    y_te = torch.from_numpy(data["y_test"]).long()

    model = CharMLP(
        vocab_size=data["n_classes"],
        n_classes=data["n_classes"],
        context_size=data["context_size"],
        emb_dim=32,
        hidden=[256, 128],
    )
    t0 = time.time()
    out = train_classifier(
        model, x_tr, y_tr, x_te, y_te, epochs=epochs, batch_size=512, device=device
    )
    elapsed = time.time() - t0
    acc = out["final"]["accuracy"]
    print(f"  accuracy={acc:.4f}  time={elapsed:.1f}s")
    return {
        "model": "backprop_nn",
        "accuracy": float(acc),
        "seconds": elapsed,
        "epochs": epochs,
    }


def run_ff(
    data,
    epochs: int = 12,
    units_per_class: int = 16,
    max_train: int = 40_000,
    device: torch.device | None = None,
) -> dict:
    print("\n=== Forward-Forward competitive (next-char) ===")
    device = device or torch.device("cpu")
    n_classes = data["n_classes"]

    x = windows_to_bow(data["x_train"], n_classes)
    y = data["y_train"]
    if len(x) > max_train:
        idx = np.random.default_rng(1).choice(len(x), size=max_train, replace=False)
        x, y = x[idx], y[idx]
    x_te = windows_to_bow(data["x_test"], n_classes)

    x_tr = torch.from_numpy(x).float()
    y_tr = torch.from_numpy(y).long()
    x_te_t = torch.from_numpy(x_te).float()
    y_te = torch.from_numpy(data["y_test"]).long()

    net = CompetitiveFFNet(
        in_dim=x_tr.shape[1],
        n_classes=n_classes,
        n_layers=2,
        units_per_class=units_per_class,
    )
    t0 = time.time()
    net.fit(x_tr, y_tr, epochs=epochs, batch_size=512, device=device)
    with torch.no_grad():
        preds = []
        for i in range(0, len(x_te_t), 512):
            preds.append(net.predict(x_te_t[i : i + 512].to(device)).cpu())
        pred = torch.cat(preds)
        acc = (pred == y_te).float().mean().item()
    elapsed = time.time() - t0
    print(f"  accuracy={acc:.4f}  time={elapsed:.1f}s")
    return {
        "model": "forward_forward_competitive",
        "accuracy": float(acc),
        "seconds": elapsed,
        "epochs_per_layer": epochs,
        "units_per_class": units_per_class,
        "train_subset": int(len(x_tr)),
        "n_classes": n_classes,
        "note": "softmax CE over per-class goodness on scaled char windows",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", type=int, default=32)
    parser.add_argument("--max-samples", type=int, default=60_000)
    parser.add_argument("--bp-epochs", type=int, default=8)
    parser.add_argument("--ff-epochs", type=int, default=15)
    parser.add_argument("--skip-ff", action="store_true")
    args = parser.parse_args()

    data = prepare_next_char(
        context_size=args.context,
        max_samples=args.max_samples,
    )
    print(
        f"Task=next_char  train={len(data['y_train'])}  test={len(data['y_test'])}  "
        f"context={data['context_size']}  vocab/classes={data['n_classes']}"
    )

    results = [
        run_knn(data),
        run_backprop(data, epochs=args.bp_epochs),
    ]
    if not args.skip_ff:
        results.append(run_ff(data, epochs=args.ff_epochs))

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "next_char.json"
    payload = {
        "task": "next_char",
        "dataset": "CLEAR Excerpts",
        "context_size": data["context_size"],
        "n_classes": data["n_classes"],
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
