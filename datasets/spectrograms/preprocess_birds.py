"""
Convert the Western Mediterranean Wetland Birds spectrograms (Zenodo record 7505820)
into the tensors that main_pytorch.py and knn_baseline.py expect.

Step 1 - look at the data and find the metadata column names:
    python preprocess_birds.py --root ./wmwb --inspect

Step 2 - build the tensors (split by Xeno-Canto recording, NOT by clip):
    python preprocess_birds.py --root ./wmwb --file_col <column> --group_col <column>

--root must contain the unzipped spectrograms (one folder per species with .npy files)
and metadata.csv. Output (default ./bird_data):
    bird_train_x.pt  bird_train_y.pt  bird_test_x.pt  bird_test_y.pt
    label_map.json   norm_stats.json

Requires: numpy, Pillow, torch.
"""
import argparse
import csv
import json
import os

import numpy as np
from PIL import Image

RESAMPLE = getattr(Image, 'Resampling', Image).BILINEAR


def find_npy(root):
    """All (species, path) pairs; species = name of the folder holding the .npy file."""
    items = []
    for dirpath, _, files in os.walk(root):
        for f in sorted(files):
            if f.endswith('.npy'):
                items.append((os.path.basename(dirpath), os.path.join(dirpath, f)))
    return items


def read_meta(path):
    with open(path, newline='', encoding='utf-8-sig') as fh:
        sample = fh.read(4096)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=',;\t')
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.DictReader(fh, dialect=dialect))
    return (list(rows[0].keys()) if rows else []), rows


def stem(x):
    return os.path.splitext(os.path.basename(str(x).strip()))[0]


def load_spec(path, size):
    a = np.squeeze(np.load(path).astype(np.float32))
    if a.ndim != 2:
        raise ValueError('{} has shape {} after squeeze; expected 2-D'.format(path, a.shape))
    # resize to size x size (same treatment for every clip)
    return np.asarray(Image.fromarray(a).resize((size, size), RESAMPLE), dtype=np.float32)


def inspect(root, meta_path):
    items = find_npy(root)
    print('{} .npy files found under {}'.format(len(items), root))
    counts = {}
    for sp, _ in items:
        counts[sp] = counts.get(sp, 0) + 1
    for sp in sorted(counts):
        print('  {:<30} {} clips'.format(sp, counts[sp]))
    if items:
        a = np.load(items[0][1])
        print('\nExample file: {}\n  shape={} dtype={} min={:.3f} max={:.3f}'.format(
            items[0][1], a.shape, a.dtype, a.min(), a.max()))
    if os.path.exists(meta_path):
        header, rows = read_meta(meta_path)
        print('\nmetadata.csv: {} rows'.format(len(rows)))
        print('  columns:', header)
        for r in rows[:3]:
            print('  ', r)
        print('\nPick the column holding the spectrogram file name (--file_col) and the column')
        print('identifying the source Xeno-Canto recording (--group_col).')
    else:
        print('\nNo metadata file at', meta_path)


def build(root, meta_path, file_col, group_col, size=64, test_frac=0.2, seed=0):
    items = find_npy(root)
    if not items:
        raise SystemExit('No .npy files found under ' + root)
    header, rows = read_meta(meta_path)
    for col in (file_col, group_col):
        if col not in header:
            raise SystemExit('Column "{}" not in metadata.csv. Columns: {}'.format(col, header))
    stem_to_group = {stem(r[file_col]): r[group_col] for r in rows}

    # attach a recording id to every clip; drop clips we cannot match
    matched, unmatched = [], 0
    for sp, p in items:
        g = stem_to_group.get(stem(p))
        if g is None:
            unmatched += 1
        else:
            matched.append((sp, g, p))
    print('{} clips matched to a recording, {} unmatched (dropped)'.format(len(matched), unmatched))
    if not matched:
        raise SystemExit('No clip matched the metadata. Check --file_col (file names must match the .npy names).')

    # species -> recording -> clip paths
    tree = {}
    for sp, g, p in matched:
        tree.setdefault(sp, {}).setdefault(g, []).append(p)

    rng = np.random.RandomState(seed)
    train, test, classes = [], [], []
    for sp in sorted(tree):
        groups = sorted(tree[sp])
        if len(groups) < 2:
            print('Dropping "{}": only {} recording (cannot split by recording)'.format(sp, len(groups)))
            continue
        rng.shuffle(groups)
        n_test = max(1, int(round(test_frac * len(groups))))
        classes.append(sp)
        label = len(classes) - 1
        for i, g in enumerate(groups):
            (test if i < n_test else train).extend((p, label) for p in tree[sp][g])

    print('{} species kept; {} train clips, {} test clips'.format(len(classes), len(train), len(test)))
    Xtr = np.stack([load_spec(p, size) for p, _ in train])
    ytr = np.array([l for _, l in train], dtype=np.int64)
    Xte = np.stack([load_spec(p, size) for p, _ in test])
    yte = np.array([l for _, l in test], dtype=np.int64)

    # scale to [0, 1] using TRAIN statistics only (1st-99th percentile, then clip)
    lo, hi = np.percentile(Xtr, [1, 99])
    scale = lambda X: np.clip((X - lo) / (hi - lo + 1e-8), 0.0, 1.0).astype(np.float32)
    return scale(Xtr), ytr, scale(Xte), yte, classes, {'lo': float(lo), 'hi': float(hi), 'size': size}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True, help='folder with the unzipped spectrograms and metadata.csv')
    p.add_argument('--meta', default=None, help='metadata csv (default: <root>/metadata.csv)')
    p.add_argument('--inspect', action='store_true', help='print the data layout and exit')
    p.add_argument('--file_col', help='metadata column with the spectrogram file name')
    p.add_argument('--group_col', help='metadata column with the source recording id')
    p.add_argument('--size', type=int, default=64, help='output side length (square)')
    p.add_argument('--test_frac', type=float, default=0.2, help='fraction of recordings per species for test')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='./bird_data')
    a = p.parse_args()
    meta = a.meta or os.path.join(a.root, 'metadata.csv')

    if a.inspect:
        inspect(a.root, meta)
        return
    if not (a.file_col and a.group_col):
        raise SystemExit('Give --file_col and --group_col (run with --inspect to see the columns).')

    Xtr, ytr, Xte, yte, classes, stats = build(a.root, meta, a.file_col, a.group_col,
                                               a.size, a.test_frac, a.seed)
    import torch
    os.makedirs(a.out, exist_ok=True)
    torch.save(torch.from_numpy(Xtr).unsqueeze(1), os.path.join(a.out, 'bird_train_x.pt'))
    torch.save(torch.from_numpy(ytr).long(), os.path.join(a.out, 'bird_train_y.pt'))
    torch.save(torch.from_numpy(Xte).unsqueeze(1), os.path.join(a.out, 'bird_test_x.pt'))
    torch.save(torch.from_numpy(yte).long(), os.path.join(a.out, 'bird_test_y.pt'))
    with open(os.path.join(a.out, 'label_map.json'), 'w') as f:
        json.dump({i: c for i, c in enumerate(classes)}, f, indent=1)
    with open(os.path.join(a.out, 'norm_stats.json'), 'w') as f:
        json.dump(stats, f)

    print('\nSaved to', a.out)
    print('train x', tuple(Xtr.shape), ' test x', tuple(Xte.shape))
    print('clips per species (train/test):')
    for i, c in enumerate(classes):
        print('  {:<30} {:>5} / {:>5}'.format(c, int((ytr == i).sum()), int((yte == i).sum())))


if __name__ == '__main__':
    main()
