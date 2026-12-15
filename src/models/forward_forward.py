"""Forward-Forward MLP adapted from mpezeshki/pytorch_forward_forward (CPU-friendly)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm


def overlay_y_on_x(x: torch.Tensor, y: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Replace the first n_classes features with a one-hot label scaled to x.max()."""
    x_ = x.clone()
    x_[:, :n_classes] = 0.0
    scale = x.max().clamp_min(1.0)
    x_[torch.arange(x_.size(0), device=x_.device), y] = scale
    return x_


class FFLayer(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        lr: float = 0.03,
        threshold: float = 2.0,
        epochs: int = 50,
    ):
        super().__init__(in_features, out_features)
        self.relu = nn.ReLU()
        self.opt = Adam(self.parameters(), lr=lr)
        self.threshold = threshold
        self.num_epochs = epochs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_dir = x / (x.norm(2, 1, keepdim=True) + 1e-4)
        return self.relu(torch.mm(x_dir, self.weight.T) + self.bias.unsqueeze(0))

    def train_layer(self, x_pos: torch.Tensor, x_neg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for _ in tqdm(range(self.num_epochs), leave=False, desc="FF layer"):
            g_pos = self.forward(x_pos).pow(2).mean(1)
            g_neg = self.forward(x_neg).pow(2).mean(1)
            loss = torch.log(
                1
                + torch.exp(
                    torch.cat([-g_pos + self.threshold, g_neg - self.threshold])
                )
            ).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        return self.forward(x_pos).detach(), self.forward(x_neg).detach()


class ForwardForwardNet(nn.Module):
    def __init__(
        self,
        dims: list[int],
        n_classes: int,
        device: torch.device | None = None,
        lr: float = 0.03,
        threshold: float = 2.0,
        layer_epochs: int = 50,
    ):
        super().__init__()
        self.n_classes = n_classes
        self.device = device or torch.device("cpu")
        self.layers = nn.ModuleList(
            [
                FFLayer(dims[i], dims[i + 1], lr=lr, threshold=threshold, epochs=layer_epochs)
                for i in range(len(dims) - 1)
            ]
        )
        self.to(self.device)

    def encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        h = x
        outs = []
        for layer in self.layers:
            h = layer(h)
            outs.append(h)
        return outs

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        goodness_per_label = []
        for label in range(self.n_classes):
            y = torch.full((x.size(0),), label, dtype=torch.long, device=self.device)
            h = overlay_y_on_x(x, y, self.n_classes)
            goodness = []
            for layer in self.layers:
                h = layer(h)
                goodness.append(h.pow(2).mean(1))
            goodness_per_label.append(sum(goodness).unsqueeze(1))
        return torch.cat(goodness_per_label, 1).argmax(1)

    def fit(self, x: torch.Tensor, y: torch.Tensor) -> None:
        x = x.to(self.device)
        y = y.to(self.device)
        x_pos = overlay_y_on_x(x, y, self.n_classes)
        rnd = torch.randperm(x.size(0), device=self.device)
        # Ensure negatives are not accidentally correct labels where possible
        y_neg = y[rnd]
        same = y_neg == y
        if same.any():
            y_neg = y_neg.clone()
            y_neg[same] = (y_neg[same] + 1) % self.n_classes
        x_neg = overlay_y_on_x(x, y_neg, self.n_classes)

        h_pos, h_neg = x_pos, x_neg
        for i, layer in enumerate(self.layers):
            print(f"  training FF layer {i}...")
            h_pos, h_neg = layer.train_layer(h_pos, h_neg)
