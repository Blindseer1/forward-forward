"""Forward-Forward MLP (Hinton, 2022).

Taken from the andrei-clear-text branch (src/models/forward_forward.py, itself adapted
from mpezeshki/pytorch_forward_forward). The layer, goodness and loss are unchanged.
Changes:

* ``overlay="concat"`` (default) appends the one-hot label to the features instead of
  overwriting the first n_classes features (needed for short tabular inputs).
  ``overlay="replace"`` keeps the original behaviour.
* The label scale is fixed at fit time. The original used ``x.max()`` of whatever batch
  was passed, so train and test inputs could get different label scales.
* Negative labels are re-sampled every epoch instead of once.
* ``goodness_per_label`` returns the full goodness matrix, used for decoding
  regression bins (see ``FFRegressor``).
* softplus(z) replaces log(1 + exp(z)): same value, numerically stable.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam


class FFLayer(nn.Linear):
    def __init__(self, in_features: int, out_features: int, lr: float = 0.03,
                 threshold: float = 2.0, epochs: int = 50):
        super().__init__(in_features, out_features)
        self.relu = nn.ReLU()
        self.opt = Adam(self.parameters(), lr=lr)
        self.threshold = threshold
        self.num_epochs = epochs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_dir = x / (x.norm(2, 1, keepdim=True) + 1e-4)
        return self.relu(torch.mm(x_dir, self.weight.T) + self.bias.unsqueeze(0))

    def train_step(self, x_pos: torch.Tensor, x_neg: torch.Tensor) -> float:
        g_pos = self.forward(x_pos).pow(2).mean(1)
        g_neg = self.forward(x_neg).pow(2).mean(1)
        loss = F.softplus(torch.cat([-g_pos + self.threshold, g_neg - self.threshold])).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return loss.item()


class ForwardForwardNet(nn.Module):
    def __init__(self, dims: list[int], n_classes: int, device: torch.device | None = None,
                 lr: float = 0.03, threshold: float = 2.0, layer_epochs: int = 50,
                 overlay: str = "concat", label_scale: float | None = None):
        super().__init__()
        self.n_classes = n_classes
        self.overlay = overlay
        self.device = device or torch.device("cpu")
        self.fixed_label_scale = label_scale  # None -> max |x| of the training data (original)
        self.label_scale = 1.0
        d0 = dims[0] + (n_classes if overlay == "concat" else 0)
        dims = [d0, *dims[1:]]
        self.layers = nn.ModuleList([
            FFLayer(dims[i], dims[i + 1], lr=lr, threshold=threshold, epochs=layer_epochs)
            for i in range(len(dims) - 1)
        ])
        self.to(self.device)

    def overlay_y_on_x(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        onehot = F.one_hot(y, self.n_classes).float() * self.label_scale
        if self.overlay == "concat":
            return torch.cat([onehot, x], dim=1)
        x_ = x.clone()
        x_[:, :self.n_classes] = onehot
        return x_

    def _random_wrong(self, y: torch.Tensor) -> torch.Tensor:
        return (y + torch.randint(1, self.n_classes, y.shape, device=y.device)) % self.n_classes

    def _through(self, h: torch.Tensor, n_layers: int) -> torch.Tensor:
        for layer in self.layers[:n_layers]:
            h = layer(h)
        return h

    @torch.no_grad()
    def goodness_per_label(self, x: torch.Tensor, skip_first: bool = False) -> torch.Tensor:
        """[N, n_classes] goodness summed over layers for every candidate label."""
        x = x.to(self.device)
        out = []
        for label in range(self.n_classes):
            y = torch.full((x.size(0),), label, dtype=torch.long, device=self.device)
            h, total = self.overlay_y_on_x(x, y), 0
            for i, layer in enumerate(self.layers):
                h = layer(h)
                if not (skip_first and i == 0 and len(self.layers) > 1):
                    total = total + h.pow(2).mean(1)
            out.append(total)
        return torch.stack(out, 1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.goodness_per_label(x).argmax(1)

    def fit(self, x: torch.Tensor, y: torch.Tensor, verbose: bool = True) -> list[list[float]]:
        """Greedy layer-wise training, full batch (as in the original)."""
        x, y = x.to(self.device), y.to(self.device)
        self.label_scale = (self.fixed_label_scale if self.fixed_label_scale is not None
                            else float(x.abs().max().clamp_min(1.0)))
        x_pos = self.overlay_y_on_x(x, y)
        losses = []
        for i, layer in enumerate(self.layers):
            with torch.no_grad():
                h_pos = self._through(x_pos, i)
            layer_losses = []
            for ep in range(layer.num_epochs):
                with torch.no_grad():  # fresh negatives every epoch
                    h_neg = self._through(self.overlay_y_on_x(x, self._random_wrong(y)), i)
                layer_losses.append(layer.train_step(h_pos, h_neg))
            if verbose:
                print(f"  FF layer {i}: loss {layer_losses[0]:.4f} -> {layer_losses[-1]:.4f}")
            losses.append(layer_losses)
        return losses


class FFRegressor:
    """Regression with a Forward-Forward classifier over quantile bins of the target.

    The target range is cut into ``n_bins`` quantile bins (training data only) and every
    bin is a class label. Two decodings are supported:
      * ``argmax``: the median of the bin with the highest goodness
      * ``soft``:   the expected value under softmax(goodness / T) over the bin medians
    """

    def __init__(self, n_features: int, n_bins: int = 30, hidden: tuple[int, ...] = (500, 500),
                 device: torch.device | None = None, lr: float = 0.03, threshold: float = 2.0,
                 layer_epochs: int = 500, label_scale: float | None = None, seed: int = 0):
        self.n_bins, self.seed = n_bins, seed
        torch.manual_seed(seed)
        self.net = ForwardForwardNet([n_features, *hidden], n_bins, device=device, lr=lr,
                                     threshold=threshold, layer_epochs=layer_epochs,
                                     label_scale=label_scale)

    def fit(self, x: np.ndarray, y: np.ndarray, verbose: bool = True):
        qs = np.quantile(y, np.linspace(0, 1, self.n_bins + 1))
        self.edges = qs[1:-1]
        bins = np.digitize(y, self.edges)
        self.centers = np.array([np.median(y[bins == b]) if np.any(bins == b) else np.nan
                                 for b in range(self.n_bins)])
        self.centers = np.where(np.isnan(self.centers), (qs[:-1] + qs[1:]) / 2, self.centers)
        torch.manual_seed(self.seed)
        self.net.fit(torch.as_tensor(x, dtype=torch.float32),
                     torch.as_tensor(bins, dtype=torch.long), verbose=verbose)
        return self

    def goodness(self, x: np.ndarray) -> np.ndarray:
        return self.net.goodness_per_label(torch.as_tensor(x, dtype=torch.float32)).cpu().numpy()

    def decode(self, g: np.ndarray, mode: str = "soft", temperature: float = 0.05) -> np.ndarray:
        if mode == "argmax":
            return self.centers[g.argmax(1)]
        z = (g - g.max(1, keepdims=True)) / temperature
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        return p @ self.centers

    def bin_accuracy(self, g: np.ndarray, y: np.ndarray) -> float:
        return float((g.argmax(1) == np.digitize(y, self.edges)).mean())
