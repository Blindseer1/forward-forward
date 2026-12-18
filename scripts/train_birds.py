"""Bird-song classification (Western Mediterranean Wetlands Birds spectrograms) with the
Forward-Forward CNN, plus the backprop CNN baseline.

    python scripts/train_birds.py                     # FF-CNN + BP-CNN, 30 epochs
    python scripts/train_birds.py --models ff         # FF only
    python scripts/train_birds.py --epochs 2 --tag _smoke

Data: datasets/spectrograms/bird_data/ (made by datasets/spectrograms/preprocess_birds.py):
bird_{train,test}_{x,y}.pt with x = [N, 1, S, S] in [0, 1] and label_map.json. The train/test
split is already by Xeno-Canto recording.

Validation is split by recording as well: neighbouring 1 s clips of one recording are
near-duplicates, so a random clip split would leak. Recording ids are rebuilt from
metadata.csv by replaying preprocess_birds.py's deterministic split, and cached in
bird_data/train_recordings.json. If neither is available, the script falls back to a random
clip split and warns about it.

Classes are imbalanced (majority class = 20 % of test), so balanced accuracy and macro-F1
are reported next to accuracy. Results go to results/images_bird.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (DATASETS_DIR, Timer, get_device, save_results, set_seed,  # noqa: E402
                    standardize_images, train_val_split)
from models.cnn_backprop import BackpropCNN, train_backprop_cnn  # noqa: E402
from models.ff_conv import FFConvNet, train_ff_conv  # noqa: E402

SPEC_ROOT = DATASETS_DIR / "spectrograms"


def load_birds(bird_dir: Path):
    load = lambda n: torch.load(bird_dir / n)  # noqa: E731
    x_tr, y_tr = load("bird_train_x.pt").float(), load("bird_train_y.pt").long()
    x_te, y_te = load("bird_test_x.pt").float(), load("bird_test_y.pt").long()
    assert x_tr.shape[-1] == x_tr.shape[-2], "spectrograms must be square"
    names = list(json.loads((bird_dir / "label_map.json").read_text()).values())
    return x_tr, y_tr, x_te, y_te, names


def rebuild_train_recordings(root: Path, y_tr: torch.Tensor, seed: int = 0, test_frac: float = 0.2):
    """Replay preprocess_birds.py's split to get the recording id of every training clip.

    Uses only file names + metadata.csv (no spectrograms are loaded). Returns None if the raw
    folders are missing or the replay does not reproduce the saved labels exactly.
    """
    meta = root / "metadata.csv"
    if not meta.exists():
        return None
    with open(meta, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))
    stem2rec = {os.path.splitext(r["spectrogram_name"])[0]: r["audio_name"] for r in rows}
    tree: dict = {}
    for dirpath, _, files in os.walk(root):
        for f in sorted(files):
            if f.endswith(".npy"):
                g = stem2rec.get(os.path.splitext(f)[0])
                if g is not None:
                    tree.setdefault(os.path.basename(dirpath), {}).setdefault(g, []).append(f)
    rng = np.random.RandomState(seed)
    labels, recs, label = [], [], -1
    for sp in sorted(tree):
        groups = sorted(tree[sp])
        if len(groups) < 2:
            continue
        rng.shuffle(groups)
        n_test = max(1, int(round(test_frac * len(groups))))
        label += 1
        for g in groups[n_test:]:
            labels += [label] * len(tree[sp][g])
            recs += [g] * len(tree[sp][g])
    return recs if labels == y_tr.tolist() else None


def train_recordings(bird_dir: Path, y_tr: torch.Tensor):
    cache = bird_dir / "train_recordings.json"
    if cache.exists():
        recs = json.loads(cache.read_text())
        if len(recs) == len(y_tr):
            return recs
    recs = rebuild_train_recordings(SPEC_ROOT, y_tr)
    if recs is not None:
        cache.write_text(json.dumps(recs))
    return recs


def group_val_split(y: torch.Tensor, recs: list[str], val_frac: float, seed: int):
    """Hold out ~val_frac of each species' recordings (at least one) for validation."""
    rng = np.random.RandomState(seed)
    y = y.numpy()
    recs = np.asarray(recs)
    val_mask = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        groups = np.unique(recs[y == c])
        rng.shuffle(groups)
        n_val = max(1, int(round(val_frac * len(groups)))) if len(groups) > 1 else 0
        val_mask |= (y == c) & np.isin(recs, groups[:n_val])
    return torch.as_tensor(np.where(~val_mask)[0]), torch.as_tensor(np.where(val_mask)[0])


def metrics(y_true: torch.Tensor, y_pred: torch.Tensor, names: list[str]) -> dict:
    t, p = y_true.cpu().numpy(), y_pred.cpu().numpy()
    return {"acc": float((t == p).mean()),
            "balanced_acc": float(balanced_accuracy_score(t, p)),
            "macro_f1": float(f1_score(t, p, average="macro")),
            "per_class_acc": {names[c]: float((p[t == c] == c).mean()) for c in np.unique(t)}}


@torch.no_grad()
def predict_bp(model, x, batch_size: int = 1000):
    model.eval()
    return torch.cat([model(x[i:i + batch_size]).argmax(1) for i in range(0, len(x), batch_size)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bird-dir", default=str(SPEC_ROOT / "bird_data"))
    p.add_argument("--models", nargs="+", default=["ff", "bp"], choices=["ff", "bp"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--channels", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--bp-lr", type=float, default=1e-3)
    p.add_argument("--ff-lr", type=float, default=1e-3)
    p.add_argument("--ff-loss", choices=["symba", "threshold"], default="symba")
    p.add_argument("--ff-alpha", type=float, default=20.0)
    p.add_argument("--ff-threshold", type=float, default=2.0)
    p.add_argument("--ff-neg", choices=["hard", "random"], default="hard")
    p.add_argument("--ff-candidates", type=int, default=9)
    p.add_argument("--val-frac", type=float, default=0.1, help="fraction of recordings per species")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--tag", default="", help="suffix for the results file")
    a = p.parse_args()

    set_seed(a.seed)
    dev = get_device(a.device)
    bird_dir = Path(a.bird_dir)
    x_tr, y_tr, x_te, y_te, names = load_birds(bird_dir)
    n_classes, in_ch, side = len(names), x_tr.shape[1], x_tr.shape[-1]

    recs = train_recordings(bird_dir, y_tr)
    if recs is not None:
        tr_idx, va_idx = group_val_split(y_tr, recs, a.val_frac, a.seed)
        val_kind = "by recording"
    else:
        print("WARNING: recording ids unavailable -> random clip validation split (optimistic)")
        tr_idx, va_idx = train_val_split(len(x_tr), a.val_frac, a.seed)
        val_kind = "random clips"
    x_fit, y_fit, x_val, y_val = x_tr[tr_idx], y_tr[tr_idx], x_tr[va_idx], y_tr[va_idx]
    x_fit, x_val, x_te = standardize_images(x_fit, x_val, x_te)
    x_fit, y_fit, x_val, y_val, x_te, y_te = (t.to(dev) for t in (x_fit, y_fit, x_val, y_val, x_te, y_te))
    majority = torch.bincount(y_te.cpu()).max().item() / len(y_te)
    print(f"birds: {len(x_fit)} train / {len(x_val)} val ({val_kind}) / {len(x_te)} test clips, "
          f"{in_ch}x{side}x{side}, {n_classes} species, majority-class test acc {majority:.3f}, device={dev}")

    results = []
    if "bp" in a.models:
        print("\n=== Backprop CNN ===")
        set_seed(a.seed)
        model = BackpropCNN(in_ch, n_classes, side, tuple(a.channels)).to(dev)
        with Timer() as t:
            hist = train_backprop_cnn(model, x_fit, y_fit, x_val, y_val, epochs=a.epochs,
                                      batch_size=a.batch_size, lr=a.bp_lr)
        val_m = metrics(y_val, predict_bp(model, x_val), names)
        te_m = metrics(y_te, predict_bp(model, x_te), names)
        print("  VAL acc={acc:.4f} bal_acc={balanced_acc:.4f}".format(**val_m),
              "| TEST acc={acc:.4f} bal_acc={balanced_acc:.4f} macro_f1={macro_f1:.4f}".format(**te_m),
              f"({t.seconds:.0f}s)")
        results.append({"model": "backprop_cnn", "test_acc": te_m["acc"], "final_val_acc": val_m["acc"],
                        "test_balanced_acc": te_m["balanced_acc"], "test_macro_f1": te_m["macro_f1"],
                        "val_balanced_acc": val_m["balanced_acc"],
                        "test_per_class_acc": te_m["per_class_acc"], "epochs": a.epochs, "lr": a.bp_lr,
                        "batch_size": a.batch_size, "channels": a.channels,
                        "params": sum(q.numel() for q in model.parameters()),
                        "seconds": round(t.seconds, 1), "history": hist})

    if "ff" in a.models:
        print("\n=== Forward-Forward CNN ===")
        set_seed(a.seed)
        net = FFConvNet(in_ch, n_classes, side, tuple(a.channels), threshold=a.ff_threshold,
                        loss=a.ff_loss, alpha=a.ff_alpha).to(dev)
        with Timer() as t:
            hist = train_ff_conv(net, x_fit, y_fit, x_val, y_val, epochs=a.epochs, batch_size=a.batch_size,
                                 lr=a.ff_lr, neg_mode=a.ff_neg, n_candidates=a.ff_candidates)
        val_m = metrics(y_val, net.predict(x_val), names)
        te_m = metrics(y_te, net.predict(x_te), names)
        print("  VAL acc={acc:.4f} bal_acc={balanced_acc:.4f}".format(**val_m),
              "| TEST acc={acc:.4f} bal_acc={balanced_acc:.4f} macro_f1={macro_f1:.4f}".format(**te_m),
              f"({t.seconds:.0f}s)")
        results.append({"model": "forward_forward_cnn", "test_acc": te_m["acc"], "final_val_acc": val_m["acc"],
                        "test_balanced_acc": te_m["balanced_acc"], "test_macro_f1": te_m["macro_f1"],
                        "val_balanced_acc": val_m["balanced_acc"],
                        "test_per_class_acc": te_m["per_class_acc"], "epochs": a.epochs, "lr": a.ff_lr,
                        "batch_size": a.batch_size, "channels": a.channels, "loss": a.ff_loss,
                        "alpha": a.ff_alpha, "threshold": a.ff_threshold, "negatives": a.ff_neg,
                        "n_candidates": a.ff_candidates, "label_every_layer": True,
                        "params": sum(q.numel() for q in net.parameters()),
                        "seconds": round(t.seconds, 1), "history": hist})

    save_results(f"images_bird{a.tag}.json", {
        "task": "image_classification", "dataset": "bird", "n_classes": n_classes,
        "species": names, "seed": a.seed, "input": [in_ch, side, side],
        "split": {"train": len(x_fit), "val": len(x_val), "test": len(x_te),
                  "val_split": val_kind, "test_split": "by recording (preprocess_birds.py)"},
        "majority_class_test_acc": majority,
        "results": results,
    })


if __name__ == "__main__":
    main()
