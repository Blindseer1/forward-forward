"""Train KNN / Backprop NN / Forward-Forward on CLEAR text classification."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_clear import prepare_readability_bins, prepare_text_classification  # noqa: E402
from models.backprop_nn import MLP, train_classifier  # noqa: E402
from models.competitive_ff import CompetitiveFFNet  # noqa: E402
from models.forward_forward import ForwardForwardNet  # noqa: E402


def run_knn(data, k: int = 7) -> dict:
    print("\n=== KNN ===")
    t0 = time.time()
    clf = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    clf.fit(data["x_train"], data["y_train"])
    pred = clf.predict(data["x_test"])
    acc = accuracy_score(data["y_test"], pred)
    elapsed = time.time() - t0
    print(f"  accuracy={acc:.4f}  time={elapsed:.1f}s")
    print(classification_report(data["y_test"], pred, target_names=data["label_names"]))
    return {"model": "knn", "accuracy": float(acc), "seconds": elapsed, "k": k}


def run_backprop(data, epochs: int = 15, device: torch.device | None = None) -> dict:
    print("\n=== Backprop NN ===")
    device = device or torch.device("cpu")
    x_tr = torch.from_numpy(data["x_train"])
    y_tr = torch.from_numpy(data["y_train"])
    x_te = torch.from_numpy(data["x_test"])
    y_te = torch.from_numpy(data["y_test"])
    model = MLP(in_dim=x_tr.shape[1], n_classes=data["n_classes"], hidden=[256, 128])
    t0 = time.time()
    out = train_classifier(model, x_tr, y_tr, x_te, y_te, epochs=epochs, device=device)
    elapsed = time.time() - t0
    acc = out["final"]["accuracy"]
    print(f"  accuracy={acc:.4f}  time={elapsed:.1f}s")
    return {
        "model": "backprop_nn",
        "accuracy": float(acc),
        "seconds": elapsed,
        "epochs": epochs,
    }


def run_ff_classic(
    data,
    layer_epochs: int = 40,
    hidden: int = 256,
    device: torch.device | None = None,
    max_train: int = 4000,
) -> dict:
    print("\n=== Forward-Forward (Hinton / Pezeshki overlay) ===")
    device = device or torch.device("cpu")
    x = data["x_train"]
    y = data["y_train"]
    if len(x) > max_train:
        idx = np.random.default_rng(0).choice(len(x), size=max_train, replace=False)
        x, y = x[idx], y[idx]

    n_classes = data["n_classes"]
    if x.shape[1] < n_classes:
        pad = np.zeros((x.shape[0], n_classes - x.shape[1]), dtype=np.float32)
        x = np.concatenate([x, pad], axis=1)
        x_te = np.concatenate(
            [
                data["x_test"],
                np.zeros(
                    (data["x_test"].shape[0], n_classes - data["x_test"].shape[1]),
                    dtype=np.float32,
                ),
            ],
            axis=1,
        )
    else:
        x_te = data["x_test"]

    x_tr = torch.from_numpy(x).float()
    y_tr = torch.from_numpy(y).long()
    x_te_t = torch.from_numpy(x_te).float()
    y_te = torch.from_numpy(data["y_test"]).long()

    net = ForwardForwardNet(
        dims=[x_tr.shape[1], hidden, hidden],
        n_classes=n_classes,
        device=device,
        layer_epochs=layer_epochs,
    )
    t0 = time.time()
    net.fit(x_tr, y_tr)
    with torch.no_grad():
        preds = []
        for i in range(0, len(x_te_t), 512):
            preds.append(net.predict(x_te_t[i : i + 512].to(device)).cpu())
        pred = torch.cat(preds)
        acc = (pred == y_te).float().mean().item()
    elapsed = time.time() - t0
    print(f"  accuracy={acc:.4f}  time={elapsed:.1f}s")
    return {
        "model": "forward_forward_overlay",
        "accuracy": float(acc),
        "seconds": elapsed,
        "layer_epochs": layer_epochs,
        "train_subset": int(len(x_tr)),
        "source": "adapted from mpezeshki/pytorch_forward_forward",
    }


def run_ff_competitive(
    data,
    epochs: int = 20,
    units_per_class: int = 64,
    device: torch.device | None = None,
) -> dict:
    print("\n=== Forward-Forward (competitive / CE goodness) ===")
    device = device or torch.device("cpu")
    x_tr = torch.from_numpy(data["x_train"]).float()
    y_tr = torch.from_numpy(data["y_train"]).long()
    x_te = torch.from_numpy(data["x_test"]).float()
    y_te = torch.from_numpy(data["y_test"]).long()

    net = CompetitiveFFNet(
        in_dim=x_tr.shape[1],
        n_classes=data["n_classes"],
        n_layers=2,
        units_per_class=units_per_class,
    )
    t0 = time.time()
    net.fit(x_tr, y_tr, epochs=epochs, device=device)
    with torch.no_grad():
        pred = net.predict(x_te.to(device)).cpu()
        acc = (pred == y_te).float().mean().item()
    elapsed = time.time() - t0
    print(f"  accuracy={acc:.4f}  time={elapsed:.1f}s")
    return {
        "model": "forward_forward_competitive",
        "accuracy": float(acc),
        "seconds": elapsed,
        "epochs_per_layer": epochs,
        "units_per_class": units_per_class,
        "note": "softmax CE over per-class goodness; no negative data",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        choices=["category", "readability"],
        default="category",
        help="category=Lit/Info; readability=BT_easiness terciles",
    )
    parser.add_argument("--ff-epochs", type=int, default=40)
    parser.add_argument("--bp-epochs", type=int, default=15)
    parser.add_argument("--skip-ff", action="store_true")
    args = parser.parse_args()

    if args.task == "category":
        data = prepare_text_classification()
    else:
        data = prepare_readability_bins()

    print(
        f"Task={data['task']}  train={len(data['y_train'])}  "
        f"test={len(data['y_test'])}  feats={data['x_train'].shape[1]}  "
        f"classes={data['n_classes']}"
    )

    results = [
        run_knn(data),
        run_backprop(data, epochs=args.bp_epochs),
    ]
    if not args.skip_ff:
        results.append(run_ff_classic(data, layer_epochs=args.ff_epochs))
        results.append(run_ff_competitive(data, epochs=max(10, args.ff_epochs // 2)))

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"text_clf_{args.task}.json"
    payload = {
        "task": data["task"],
        "dataset": "CLEAR",
        "label_names": data["label_names"],
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
