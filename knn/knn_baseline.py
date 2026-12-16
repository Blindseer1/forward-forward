"""
k-NN baseline. Tunes k / weights / metric on a validation split of the training
data, then evaluates ONCE on the test set.

    python knn_baseline.py --dataset mn
    python knn_baseline.py --dataset cif --seed 0
    python knn_baseline.py --dataset bird --bird_dir ./bird_data

Datasets and bird tensor format are the same as in main_pytorch.py.
Requires: numpy, scikit-learn (plus torch/torchvision to load the data).
"""

import argparse
import csv
import itertools
import os

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

K_VALUES = [1, 3, 5, 11, 21]
WEIGHTS = ["uniform", "distance"]
METRICS = ["euclidean", "cosine"]


def load_data(dataset, bird_dir):
    """Return Xtr, ytr, Xte, yte as flat float32 arrays in [0, 1]."""
    if dataset in ("mn", "cif", "cif100"):
        import torchvision

        cls = {
            "mn": torchvision.datasets.MNIST,
            "cif": torchvision.datasets.CIFAR10,
            "cif100": torchvision.datasets.CIFAR100,
        }[dataset]
        tr = cls(root="./data", train=True, download=True)
        te = cls(root="./data", train=False, download=True)
        f = (
            lambda d: np.asarray(d.data, dtype=np.float32).reshape(len(d.data), -1)
            / 255.0
        )
        g = lambda d: np.asarray(d.targets)
        return f(tr), g(tr), f(te), g(te)
    if dataset == "bird":
        import torch

        load = lambda n: torch.load(os.path.join(bird_dir, n))
        Xtr, ytr = load("bird_train_x.pt"), load("bird_train_y.pt")
        Xte, yte = load("bird_test_x.pt"), load("bird_test_y.pt")
        f = lambda X: X.float().numpy().reshape(len(X), -1)
        return f(Xtr), ytr.numpy(), f(Xte), yte.numpy()
    raise ValueError("Unknown dataset: " + dataset)


def make_pca(X, n_components, seed):
    return (
        PCA(n_components=n_components, random_state=seed).fit(X)
        if n_components > 0
        else None
    )


def project(pca, X):
    return pca.transform(X) if pca is not None else X


def run(Xtr, ytr, Xte, yte, seed=0, pca_dim=100, val_frac=0.1, max_train=0):
    rng = np.random.RandomState(seed)
    if max_train and len(Xtr) > max_train:
        idx = rng.choice(len(Xtr), max_train, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]

    # validation split (stratified if every class has at least 2 samples)
    try:
        Xa, Xv, ya, yv = train_test_split(
            Xtr, ytr, test_size=val_frac, random_state=seed, stratify=ytr
        )
    except ValueError:
        Xa, Xv, ya, yv = train_test_split(
            Xtr, ytr, test_size=val_frac, random_state=seed
        )

    # PCA fitted on the training part only (no leakage into validation)
    pca = make_pca(Xa, pca_dim, seed)
    Xa_p, Xv_p = project(pca, Xa), project(pca, Xv)

    best = None
    results = []
    for k, w, m in itertools.product(K_VALUES, WEIGHTS, METRICS):
        knn = KNeighborsClassifier(
            n_neighbors=k, weights=w, metric=m, algorithm="brute", n_jobs=-1
        ).fit(Xa_p, ya)
        acc = accuracy_score(yv, knn.predict(Xv_p))
        results.append((k, w, m, acc))
        print("k={:<3} weights={:<8} metric={:<9} val_acc={:.4f}".format(k, w, m, acc))
        if best is None or acc > best[3]:
            best = (k, w, m, acc)
    k, w, m, val_acc = best
    print(
        "\nBest on validation: k={}, weights={}, metric={} (val_acc={:.4f})".format(
            k, w, m, val_acc
        )
    )

    # refit on ALL training data with the chosen settings, test once
    pca = make_pca(Xtr, pca_dim, seed)
    knn = KNeighborsClassifier(
        n_neighbors=k, weights=w, metric=m, algorithm="brute", n_jobs=-1
    ).fit(project(pca, Xtr), ytr)
    pred = knn.predict(project(pca, Xte))
    out = {
        "k": k,
        "weights": w,
        "metric": m,
        "val_acc": val_acc,
        "test_acc": accuracy_score(yte, pred),
        "test_balanced_acc": balanced_accuracy_score(yte, pred),
        "test_macro_f1": f1_score(yte, pred, average="macro"),
    }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cif", help="mn, cif, cif100, bird")
    p.add_argument("--bird_dir", default="./bird_data")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--pca",
        type=int,
        default=100,
        help="PCA dimensions before k-NN (0 = off; much slower on images)",
    )
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument(
        "--max_train",
        type=int,
        default=0,
        help="subsample the training set for a quick test (0 = use all)",
    )
    a = p.parse_args()

    Xtr, ytr, Xte, yte = load_data(a.dataset, a.bird_dir)
    print(
        "{}: {} train / {} test, {} features, {} classes".format(
            a.dataset, len(Xtr), len(Xte), Xtr.shape[1], len(np.unique(ytr))
        )
    )
    out = run(Xtr, ytr, Xte, yte, a.seed, a.pca, a.val_frac, a.max_train)
    print(
        "TEST: acc={test_acc:.4f}  balanced_acc={test_balanced_acc:.4f}  macro_f1={test_macro_f1:.4f}".format(
            **out
        )
    )

    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", "knn_{}_seed{}.csv".format(a.dataset, a.seed))
    row = {"method": "knn", "dataset": a.dataset, "seed": a.seed, "pca": a.pca, **out}
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(row))
        wr.writeheader()
        wr.writerow(row)
    print("Saved", path)


if __name__ == "__main__":
    main()
