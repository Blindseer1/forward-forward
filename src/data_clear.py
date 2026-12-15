"""CLEAR corpus loaders for text classification and next-character prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data" / "CLEAR.csv"
DEFAULT_XLSX = ROOT / "third_party" / "CLEAR-Corpus" / "CLEAR_corpus_final.xlsx"


def load_clear(path: Path | None = None) -> pd.DataFrame:
    csv_path = path or DEFAULT_CSV
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        xlsx = DEFAULT_XLSX
        if not xlsx.exists():
            raise FileNotFoundError(
                f"CLEAR not found at {csv_path} or {xlsx}. "
                "Clone https://github.com/scrosseye/CLEAR-Corpus into third_party/."
            )
        df = pd.read_excel(xlsx)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)

    df = df.dropna(subset=["Excerpt"]).copy()
    df["Excerpt"] = df["Excerpt"].astype(str)
    return df


def prepare_text_classification(
    test_size: float = 0.2,
    random_state: int = 42,
    max_features: int = 2000,
):
    """Binary genre classification: Lit vs Info from CLEAR Category."""
    df = load_clear()
    if "Categ" not in df.columns:
        raise KeyError("Expected column 'Categ' (Lit/Info) in CLEAR.")

    texts = df["Excerpt"].tolist()
    labels = (df["Categ"].astype(str).str.strip() == "Info").astype(int).to_numpy()

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
    )
    x_train_vec = vectorizer.fit_transform(x_train).astype(np.float32).toarray()
    x_test_vec = vectorizer.transform(x_test).astype(np.float32).toarray()

    return {
        "task": "text_classification",
        "label_names": ["Lit", "Info"],
        "x_train": x_train_vec,
        "x_test": x_test_vec,
        "y_train": y_train.astype(np.int64),
        "y_test": y_test.astype(np.int64),
        "vectorizer": vectorizer,
        "n_classes": 2,
    }


def prepare_readability_bins(
    test_size: float = 0.2,
    random_state: int = 42,
    max_features: int = 2000,
    n_bins: int = 3,
):
    """Optional: classify BT_easiness into terciles (hard / mid / easy)."""
    df = load_clear()
    texts = df["Excerpt"].tolist()
    scores = df["BT_easiness"].to_numpy()
    labels = pd.qcut(scores, q=n_bins, labels=False).astype(int).to_numpy()

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
    )
    x_train_vec = vectorizer.fit_transform(x_train).astype(np.float32).toarray()
    x_test_vec = vectorizer.transform(x_test).astype(np.float32).toarray()

    return {
        "task": "readability_bins",
        "label_names": [f"bin_{i}" for i in range(n_bins)],
        "x_train": x_train_vec,
        "x_test": x_test_vec,
        "y_train": y_train.astype(np.int64),
        "y_test": y_test.astype(np.int64),
        "vectorizer": vectorizer,
        "n_classes": n_bins,
    }


def build_char_vocab(texts: list[str], min_count: int = 5) -> dict[str, int]:
    counts: dict[str, int] = {}
    for text in texts:
        for ch in text:
            counts[ch] = counts.get(ch, 0) + 1
    chars = sorted([c for c, n in counts.items() if n >= min_count])
    # reserve 0 for unknown / padding
    return {c: i + 1 for i, c in enumerate(chars)}


def prepare_next_char(
    context_size: int = 32,
    max_samples: int = 80_000,
    test_size: float = 0.1,
    random_state: int = 42,
    min_count: int = 5,
):
    """Slide windows over CLEAR excerpts and predict the next character."""
    df = load_clear()
    texts = df["Excerpt"].tolist()
    vocab = build_char_vocab(texts, min_count=min_count)
    unk = 0

    rng = np.random.default_rng(random_state)
    xs: list[list[int]] = []
    ys: list[int] = []

    # Sample windows proportionally from each excerpt
    per_text = max(1, max_samples // max(len(texts), 1))
    for text in texts:
        if len(text) <= context_size:
            continue
        starts = rng.integers(0, len(text) - context_size, size=per_text)
        for start in starts:
            window = text[start : start + context_size]
            nxt = text[start + context_size]
            xs.append([vocab.get(ch, unk) for ch in window])
            ys.append(vocab.get(nxt, unk))
            if len(xs) >= max_samples:
                break
        if len(xs) >= max_samples:
            break

    x = np.asarray(xs, dtype=np.int64)
    y = np.asarray(ys, dtype=np.int64)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )

    return {
        "task": "next_char",
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "vocab": vocab,
        "unk_id": unk,
        "context_size": context_size,
        "n_classes": len(vocab) + 1,  # include unk/pad id 0
        "inv_vocab": {i: c for c, i in vocab.items()},
    }
