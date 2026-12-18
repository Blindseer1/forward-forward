# Forward-Forward experiments (Luca)

Compares **Forward-Forward** with classic baselines on two tasks:

1. **Image classification** on MNIST, CIFAR-10, CIFAR-100, and **bird-song spectrograms** (Western Mediterranean Wetlands Birds):
   **Forward-Forward CNN** vs a **backprop CNN** with the same conv body
2. **Building electricity forecasting** from past hourly readings (BDG2 dataset): **k-NN** vs **Forward-Forward MLP**

The PEPITA and k-NN image baselines from `main` are still in `pepita/` and `knn/`.

## Layout

```
datasets/      data (MNIST / CIFAR are git-ignored; BDG2 single-building CSV is committed)
  bdg2/        README (source + license) and VALIDITY_REPORT.md for the electricity data
  spectrograms/  bird spectrograms (raw .npy + zip git-ignored), preprocess_birds.py, bird_data/ tensors
scripts/       all code
  models/      ff_conv.py, cnn_backprop.py, forward_forward.py, knn.py
results/       *.json per experiment, SUMMARY.md tables, PROGRESS_NOTES.md, logs/
requirements/  requirements.txt
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/requirements.txt
python scripts/download_datasets.py          # MNIST, CIFAR-10, CIFAR-100, BDG2 -> datasets/
```

A CUDA GPU is used automatically when available (`--device cpu` forces CPU).

## Run

```bash
# Image classification (FF-CNN + BP-CNN) -> results/images_<dataset>.json
python scripts/train_images.py --dataset mnist
python scripts/train_images.py --dataset cifar10
python scripts/train_images.py --dataset cifar100

# Bird spectrograms (FF-CNN + BP-CNN) -> results/images_bird.json
python scripts/train_birds.py                 # add --models ff for FF only

# Electricity forecasting, 1 h and 24 h ahead (k-NN + FF) -> results/forecast_<building>.json
python scripts/train_forecast.py                    # predicts change from last reading (default)
python scripts/train_forecast.py --target level     # predicts kWh directly

# Tables for all results -> results/SUMMARY.md
python scripts/summarize_results.py

# Quick smoke tests
python scripts/train_images.py --dataset cifar10 --epochs 2 --max-train 5000 --tag _smoke
python scripts/train_forecast.py --horizons 1 --ff-epochs 100
```

`python scripts/train_images.py -h` and `python scripts/train_forecast.py -h` list every option.

## Results (seed 0, single run)

### Image classification: test accuracy at the final epoch

| Dataset | Backprop CNN | Forward-Forward CNN |
|---|---:|---:|
| MNIST | **99.48 %** | 98.75 % |
| CIFAR-10 | **80.50 %** | 71.31 % |
| CIFAR-100 | **49.32 %** | 32.60 % |

### Bird spectrograms: 20 species, 32x32, test split by recording

| Model | Test acc | Balanced acc | Macro-F1 |
|---|---:|---:|---:|
| Backprop CNN | **76.48 %** | **76.20 %** | **75.70 %** |
| Forward-Forward CNN | 65.62 % | 59.43 % | 58.42 % |

Guessing the most common species would get 19.86 % accuracy. Validation is also split by recording, because
neighbouring 1 s clips from the same recording are near-duplicates. FF has trouble with the rarest species:
it gets 7.6 % on *Anas platyrhynchos* (201 training clips), where backprop gets 36 %.

### Electricity forecasting: BDG2 `Hog_office_Shawnna`, test = 2017-09-14 → 2017-12-31, MAE in kWh (MAPE)

| Model | 1 h ahead | 24 h ahead |
|---|---:|---:|
| naive: last value | 26.02 (7.26 %) | 53.32 (14.58 %) |
| naive: same hour last week | 47.05 (12.88 %) | 47.05 (12.88 %) |
| k-NN | **15.67 (4.45 %)** | 35.91 (10.23 %) |
| Forward-Forward MLP | 16.71 (4.69 %) | **35.76 (10.08 %)** |

Both models predict the change from the last reading (`--target delta`). Predicting kWh directly
is clearly worse for both (see `results/SUMMARY.md`). Full metrics (RMSE, R², chosen hyper-parameters,
per-epoch histories) are in `results/*.json`.

## Methods

**Forward-Forward CNN** (`scripts/models/ff_conv.py`). Hinton's FF extends the MLP version from
`andrei-clear-text` to conv layers. There are 3 blocks of conv3x3 → ReLU → maxpool (64/128/256 channels).
The one-hot label is fed as constant feature maps to every block. Each block is trained only on its own
goodness (mean squared activity), using the SymBa loss `softplus(-α(g_pos − g_neg))` with α = 20.
Positive data is the image with its true label. Negative data is the image with a **hard** wrong label,
sampled from the model's own goodness over 9 random wrong labels. Activity is normalized between blocks,
so goodness can't leak to the next layer. Prediction tries every label and picks the one with the
highest total goodness. These choices were made on a CIFAR-10 validation subset: SymBa beat the
threshold loss (45 % vs 29 %), hard negatives beat random ones (45 % vs 35 %), and labels at every
layer beat first-layer-only (45 % vs 43 %).

**Backprop CNN** (`scripts/models/cnn_backprop.py`). Same conv body, plus dropout and a linear head,
trained end-to-end with cross-entropy (AdamW, cosine LR). Neither model uses data augmentation.
10 % of the training set is held out for validation, and the test set is scored once with the
final-epoch model.

**Forward-Forward MLP for forecasting** (`scripts/models/forward_forward.py`). This is the FF from
`andrei-clear-text` (Pezeshki implementation: 2 × 500 units, threshold 2.0, full-batch Adam), with these
changes: the label is concatenated instead of overwriting features, the label scale is fixed at fit time,
and negatives are re-sampled every epoch. Since FF is a classifier, the target is split into 20 quantile
bins. The prediction is the expected bin median under softmax(goodness / T), with T chosen on validation.

**k-NN** (`scripts/models/knn.py`). Same protocol as `knn/knn_baseline.py`: k, weights, and metric
are grid-searched on validation, the model is refit on train + validation, and the test set is scored once.

**Forecast features** (`scripts/forecast_data.py`): the last 24 hourly readings, the same hour on each
of the previous 7 days, and calendar features of the target hour (hour, day of week, and day of year
as sin/cos, plus a weekend flag). The split is chronological 70/15/15 and features are scaled with
training statistics only.

## Datasets

* MNIST, CIFAR-10, CIFAR-100 via `torchvision` (stored in `datasets/<name>/`, git-ignored)
* **Western Mediterranean Wetlands Birds** spectrograms (Zenodo record 7505820). To get them, unzip into
  `datasets/spectrograms/`, then run `datasets/spectrograms/preprocess_birds.py` (`--file_col spectrogram_name
  --group_col audio_name --size 32 --out bird_data`) to build `bird_data/*.pt`. Train and test are split by recording.
* **BDG2**, the Building Data Genome Project 2 (Miller et al., *Scientific Data* 2020, CC BY-SA 4.0).
  The choice of dataset and building, with the data-quality checks, is documented in
  [`datasets/bdg2/VALIDITY_REPORT.md`](datasets/bdg2/VALIDITY_REPORT.md).

## Sources

* Hinton, G. *The Forward-Forward Algorithm: Some Preliminary Investigations* (2022)
* Lee, H.-C. & Song, J. *SymBa: A Symmetric Balanced loss for Forward-Forward* (2023)
* FF MLP adapted from [`mpezeshki/pytorch_forward_forward`](https://github.com/mpezeshki/pytorch_forward_forward) via `andrei-clear-text`
