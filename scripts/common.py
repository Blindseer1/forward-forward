"""Shared helpers: paths, seeding, device selection, image loading, result files."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT / "datasets"
RESULTS_DIR = ROOT / "results"

# name -> (torchvision class name, channels, side, classes)
IMAGE_DATASETS = {
    "mnist": ("MNIST", 1, 28, 10),
    "cifar10": ("CIFAR10", 3, 32, 10),
    "cifar100": ("CIFAR100", 3, 32, 100),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_image_dataset(name: str, download: bool = False):
    """Return (x_train, y_train, x_test, y_test, n_classes) as float tensors in [0, 1].

    Images are kept as [N, C, H, W]. Files live in datasets/<name>/ (torchvision layout).
    """
    import torchvision

    cls_name, _, _, n_classes = IMAGE_DATASETS[name]
    cls = getattr(torchvision.datasets, cls_name)
    root = DATASETS_DIR / name
    tr = cls(root=str(root), train=True, download=download)
    te = cls(root=str(root), train=False, download=download)

    def to_tensor(ds):
        x = torch.as_tensor(np.asarray(ds.data), dtype=torch.float32) / 255.0
        x = x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2)  # -> NCHW
        y = torch.as_tensor(np.asarray(ds.targets), dtype=torch.long)
        return x.contiguous(), y

    x_tr, y_tr = to_tensor(tr)
    x_te, y_te = to_tensor(te)
    return x_tr, y_tr, x_te, y_te, n_classes


def standardize_images(x_tr: torch.Tensor, *others: torch.Tensor):
    """Per-channel standardization using training-set statistics only."""
    mean = x_tr.mean(dim=(0, 2, 3), keepdim=True)
    std = x_tr.std(dim=(0, 2, 3), keepdim=True)
    return [(x - mean) / std for x in (x_tr, *others)]


def train_val_split(n: int, val_frac: float, seed: int):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_val = int(round(n * val_frac))
    return perm[n_val:], perm[:n_val]


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self.t0


def save_results(filename: str, payload: dict) -> Path:
    """Write/merge a results JSON in results/ (one entry per model, newest wins)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    if path.exists():
        old = json.loads(path.read_text())
        key = lambda r: (r["model"], r.get("horizon"), r.get("target"))  # noqa: E731
        new_keys = {key(r) for r in payload["results"]}
        kept = [r for r in old.get("results", []) if key(r) not in new_keys]
        payload = {**old, **payload, "results": kept + payload["results"]}
    path.write_text(json.dumps(payload, indent=2))
    print("Saved", path.relative_to(ROOT))
    return path
