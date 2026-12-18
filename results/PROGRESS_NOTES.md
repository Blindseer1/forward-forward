# Progress notes (Luca): draft for the team report

## What I did

1. **Image classification** (MNIST, CIFAR-10, CIFAR-100): implemented a convolutional
   Forward-Forward network and a classic backprop CNN with the **same conv body**
   (3 × conv3x3/ReLU/maxpool, 64-128-256), so only the learning rule differs.
2. **Electricity forecasting**: found and validated a dataset (BDG2, see
   `datasets/bdg2/VALIDITY_REPORT.md`), built 1 h and 24 h ahead forecasting from past hourly readings,
   and compared k-NN (protocol from `knn/knn_baseline.py`) with the Forward-Forward MLP from
   `andrei-clear-text`.

## Results (seed 0)

### Images: test accuracy (final epoch)

| Dataset | Backprop CNN | FF CNN | Gap |
|---|---:|---:|---:|
| MNIST (20 ep) | 99.48 % | 98.75 % | −0.7 pp |
| CIFAR-10 (30 ep) | 80.50 % | 71.31 % | −9.2 pp |
| CIFAR-100 (30 ep) | 49.32 % | 32.60 % | −16.7 pp |

Training time on a GTX 1660 SUPER: BP ≈ 1–1.5 min, FF ≈ 6.5–12 min per dataset (FF must
score negatives and, at test time, every label).

### Bird spectrograms (20 species, 32x32, split by recording; majority class = 19.9 %)

| Model | Test acc | Balanced acc | Macro-F1 | Time |
|---|---:|---:|---:|---:|
| Backprop CNN | 76.48 % | 76.20 % | 75.70 % | 28 s |
| FF CNN | 65.62 % | 59.43 % | 58.42 % | 191 s |

FF's balanced accuracy is 6 pp below its plain accuracy, so it does worst on rare species
(*Anas platyrhynchos* 7.6 %, *Ardea purpurea* 11.4 %). Hard negatives are drawn per sample,
so rare classes rarely appear as positives. Class-balanced sampling is the obvious next step.

### Forecasting: `Hog_office_Shawnna`, MAE kWh (MAPE)

| Model | 1 h | 24 h |
|---|---:|---:|
| naive: last value | 26.02 (7.3 %) | 53.32 (14.6 %) |
| naive: same hour last week | 47.05 (12.9 %) | 47.05 (12.9 %) |
| k-NN (delta) | **15.67 (4.4 %)** | 35.91 (10.2 %) |
| FF MLP (delta) | 16.71 (4.7 %) | **35.76 (10.1 %)** |
| k-NN (level) | 27.08 (8.1 %) | 38.03 (11.4 %) |
| FF MLP (level) | 34.77 (10.6 %) | 43.73 (13.3 %) |

## Findings

* FF stays close to backprop on easy data (MNIST), but the gap grows with difficulty and the number
  of classes (CIFAR-10 → CIFAR-100).
* FF-CNN design (ablations on a CIFAR-10 subset, 6 epochs, val acc): SymBa loss 45 % vs threshold
  loss 29 %; hard negatives 45 % vs random 35 %; label at every layer 45 % vs first layer only 43 %;
  α = 20 gave 50 %.
* Forecasting: FF used as a classifier over 20 quantile bins of the target and **decoded as an expectation**
  is competitive with k-NN (it ties at 24 h ahead). Predicting the change from the last reading instead
  of the raw level is the single most important choice for both models.
* Engineering: feeding 100 one-hot label maps to every conv layer made CIFAR-100 FF extremely slow
  (GPU memory pressure). Computing the label contribution as a per-class bias map is mathematically
  identical (checked to 1e-16) and as fast as CIFAR-10.

## Next steps

* Several seeds (`--seed`) for mean ± std; for now, one run.
* Data augmentation for both CNNs (both currently overfit on CIFAR-100).
* Try Andrei's "competitive" FF (per-class goodness + CE) on images and forecasting.
* Align the JSON format and metrics with Vlad/Andrei.
