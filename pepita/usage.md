# Usage

PEPITA (`--learn_type ERIN`) and backprop (`--learn_type BP`) with one shared model (`NetConv`) on MNIST, CIFAR-10, CIFAR-100 and bird spectrograms.

Based on https://github.com/GiorgiaD/PEPITA (Dellaferrera & Kreiman, ICML 2022).

## Setup

```
pip install torch torchvision numpy matplotlib
```

Files: `main_pytorch.py`, `models.py`

## Run

```
python main_pytorch.py --dataset mn     --learn_type ERIN --seed 0
python main_pytorch.py --dataset cif    --learn_type BP   --seed 0
python main_pytorch.py --dataset cif100 --learn_type ERIN --seed 0
python main_pytorch.py --dataset bird   --learn_type ERIN --seed 0
```

MNIST and CIFAR download automatically to `./data`.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | `cif` | `mn`, `cif`, `cif100`, `bird` |
| `--learn_type` | `ERIN` | `ERIN` (PEPITA) or `BP` |
| `--model` | `NetConv` | keep the default |
| `--train_epochs` | 100 | epochs |
| `--eta` | 0.01 | learning rate |
| `--batch_size` | 50 | batch size |
| `--update_type` | `mom` | `SGD`, `mom`, or `adam` (BP only) |
| `--n_runs` | 1 | repeats |
| `--seed` | None | base seed (run `r` uses seed + `r`) |
| `--bird_dir` | `./bird_data` | folder with the bird tensors |

Use the same flags for every method so results are comparable.

## Bird data

Put these in `--bird_dir`:

- `bird_train_x.pt`, `bird_test_x.pt`: float tensors `[N, 1, H, W]`, square (H = W), values in [0, 1]
- `bird_train_y.pt`, `bird_test_y.pt`: integer class ids 0 to K-1, same mapping for train and test

The number of species is read from the labels.

## Output

Written to `res_<exp_name>_<dataset>_<model>.../`:

- `losses_run<r>.txt`
- `test_acc_run<r>.txt` (test accuracy per epoch)
- `res_summary_<exp_name>.txt` (settings)

Report the final-epoch accuracy, not the best epoch (there is no validation split).

## Notes

- Spectrograms must be square.
- Training is slow on large inputs (`compute_delta_w_conv` loops in Python).
- Keep layer names `conv1`, `fc1`, `pool` if you edit `NetConv`.
