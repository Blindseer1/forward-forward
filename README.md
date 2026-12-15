# CLEAR text experiments (Andrei / Ramulica)

Compares **KNN**, **Backprop NN**, and **Forward-Forward** on the CLEAR corpus for:

1. **Text classification** — `Categ` Lit vs Info  
2. **Next-character prediction** — windows over `Excerpt`

## Setup

```bash
pip install -r requirements.txt
```

CLEAR is already under `third_party/CLEAR-Corpus` (also exported to `data/CLEAR.csv`).

Forward-Forward is adapted from [`mpezeshki/pytorch_forward_forward`](https://github.com/mpezeshki/pytorch_forward_forward)  
(note: `Blindseer1/forward-forward` is empty).

## Run

```bash
# Genre classification (Lit / Info)
python src/train_text_clf.py --task category

# Optional: BT_easiness terciles
python src/train_text_clf.py --task readability

# Next character prediction
python src/train_nextchar.py

# Faster smoke test (skip FF)
python src/train_text_clf.py --skip-ff
python src/train_nextchar.py --skip-ff
```

Results are written to `results/*.json`.
