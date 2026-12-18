"""Image classification: Forward-Forward CNN vs classic backprop CNN.

    python scripts/train_images.py --dataset mnist
    python scripts/train_images.py --dataset cifar10 --models ff bp --epochs 30
    python scripts/train_images.py --dataset cifar100 --ff-neg random

Both models share the conv body (3 x [conv3x3 -> ReLU -> maxpool], 64/128/256 ch).
10% of the training set is held out for validation; the test set is scored
once, with the final-epoch model. Results go to results/images_<dataset>.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (IMAGE_DATASETS, Timer, get_device, load_image_dataset,  # noqa: E402
                    save_results, set_seed, standardize_images, train_val_split)
from models.cnn_backprop import BackpropCNN, accuracy, train_backprop_cnn  # noqa: E402
from models.ff_conv import FFConvNet, ff_accuracy, train_ff_conv  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(IMAGE_DATASETS))
    p.add_argument("--models", nargs="+", default=["ff", "bp"], choices=["ff", "bp"])
    p.add_argument("--epochs", type=int, default=None, help="default: 20 (MNIST) / 30 (CIFAR)")
    p.add_argument("--bp-epochs", type=int, default=None, help="override epochs for BP only")
    p.add_argument("--ff-epochs", type=int, default=None, help="override epochs for FF only")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--channels", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--bp-lr", type=float, default=1e-3)
    p.add_argument("--ff-lr", type=float, default=1e-3)
    p.add_argument("--ff-loss", choices=["symba", "threshold"], default="symba")
    p.add_argument("--ff-threshold", type=float, default=2.0)
    p.add_argument("--ff-alpha", type=float, default=20.0)
    p.add_argument("--ff-neg", choices=["hard", "random"], default="hard")
    p.add_argument("--ff-candidates", type=int, default=9, help="wrong labels scored per sample for hard negatives")
    p.add_argument("--ff-label-first-only", action="store_true", help="label only at the first layer")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--max-train", type=int, default=0, help="subsample training set (quick tests)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--tag", default="", help="suffix for the results file")
    a = p.parse_args()

    set_seed(a.seed)
    dev = get_device(a.device)
    epochs = a.epochs or (20 if a.dataset == "mnist" else 30)

    x_tr, y_tr, x_te, y_te, n_classes = load_image_dataset(a.dataset)
    if a.max_train:
        x_tr, y_tr = x_tr[:a.max_train], y_tr[:a.max_train]
    tr_idx, va_idx = train_val_split(len(x_tr), a.val_frac, a.seed)
    x_fit, y_fit, x_val, y_val = x_tr[tr_idx], y_tr[tr_idx], x_tr[va_idx], y_tr[va_idx]
    x_fit, x_val, x_te = standardize_images(x_fit, x_val, x_te)
    x_fit, y_fit, x_val, y_val, x_te, y_te = (t.to(dev) for t in (x_fit, y_fit, x_val, y_val, x_te, y_te))
    _, in_ch, side, _ = IMAGE_DATASETS[a.dataset]
    print(f"{a.dataset}: {len(x_fit)} train / {len(x_val)} val / {len(x_te)} test, "
          f"{in_ch}x{side}x{side}, {n_classes} classes, device={dev}")

    results = []
    if "bp" in a.models:
        print("\n=== Backprop CNN ===")
        set_seed(a.seed)
        ep = a.bp_epochs or epochs
        model = BackpropCNN(in_ch, n_classes, side, tuple(a.channels)).to(dev)
        with Timer() as t:
            hist = train_backprop_cnn(model, x_fit, y_fit, x_val, y_val, epochs=ep,
                                      batch_size=a.batch_size, lr=a.bp_lr)
        test_acc = accuracy(model, x_te, y_te)
        print(f"  TEST acc={test_acc:.4f}  ({t.seconds:.0f}s)")
        results.append({"model": "backprop_cnn", "test_acc": test_acc, "final_val_acc": hist[-1]["val_acc"],
                        "epochs": ep, "lr": a.bp_lr, "batch_size": a.batch_size, "channels": a.channels,
                        "params": sum(p.numel() for p in model.parameters()),
                        "seconds": round(t.seconds, 1), "history": hist})

    if "ff" in a.models:
        print("\n=== Forward-Forward CNN ===")
        set_seed(a.seed)
        ep = a.ff_epochs or epochs
        net = FFConvNet(in_ch, n_classes, side, tuple(a.channels),
                        label_every_layer=not a.ff_label_first_only,
                        threshold=a.ff_threshold, loss=a.ff_loss, alpha=a.ff_alpha).to(dev)
        with Timer() as t:
            hist = train_ff_conv(net, x_fit, y_fit, x_val, y_val, epochs=ep, batch_size=a.batch_size,
                                 lr=a.ff_lr, neg_mode=a.ff_neg, n_candidates=a.ff_candidates)
        val_acc = ff_accuracy(net, x_val, y_val)
        test_acc = ff_accuracy(net, x_te, y_te)
        print(f"  VAL acc={val_acc:.4f}  TEST acc={test_acc:.4f}  ({t.seconds:.0f}s)")
        results.append({"model": "forward_forward_cnn", "test_acc": test_acc, "final_val_acc": val_acc,
                        "epochs": ep, "lr": a.ff_lr, "batch_size": a.batch_size, "channels": a.channels,
                        "loss": a.ff_loss, "alpha": a.ff_alpha, "threshold": a.ff_threshold,
                        "negatives": a.ff_neg, "n_candidates": a.ff_candidates,
                        "label_every_layer": not a.ff_label_first_only,
                        "params": sum(p.numel() for p in net.parameters()),
                        "seconds": round(t.seconds, 1), "history": hist})

    save_results(f"images_{a.dataset}{a.tag}.json", {
        "task": "image_classification", "dataset": a.dataset, "n_classes": n_classes,
        "seed": a.seed, "split": {"train": len(x_fit), "val": len(x_val), "test": len(x_te)},
        "results": results,
    })


if __name__ == "__main__":
    main()
