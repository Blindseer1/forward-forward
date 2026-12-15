"""
Supervised Forward-Forward with per-class goodness + softmax CE.

Matches the team note: each layer acts as its own classifier; the correct
class group is pushed up, others suppressed; no negative data needed.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


class CompetitiveFFLayer(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, units_per_class: int = 64):
        super().__init__()
        self.n_classes = n_classes
        self.units_per_class = units_per_class
        self.out_dim = n_classes * units_per_class
        self.fc = nn.Linear(in_dim, self.out_dim)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc(x))
        # local layer-norm style stabilization used in many FF variants
        return h / (h.norm(2, dim=1, keepdim=True) + 1e-4)

    def goodness_logits(self, h: torch.Tensor) -> torch.Tensor:
        # [B, C, U] -> mean activity per class
        b = h.size(0)
        grouped = h.view(b, self.n_classes, self.units_per_class)
        return grouped.pow(2).mean(dim=2)


class CompetitiveFFNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        n_layers: int = 2,
        units_per_class: int = 64,
        lr: float = 1e-3,
    ):
        super().__init__()
        self.n_classes = n_classes
        layers = []
        dim = in_dim
        for _ in range(n_layers):
            layer = CompetitiveFFLayer(dim, n_classes, units_per_class)
            layers.append(layer)
            dim = layer.out_dim
        self.layers = nn.ModuleList(layers)
        self.lr = lr

    def forward_layers(self, x: torch.Tensor) -> list[torch.Tensor]:
        h = x
        outs = []
        for layer in self.layers:
            h = layer(h)
            outs.append(h)
        return outs

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        # Average class logits across layers
        logits = None
        h = x
        for layer in self.layers:
            h = layer(h)
            layer_logits = layer.goodness_logits(h)
            logits = layer_logits if logits is None else logits + layer_logits
        assert logits is not None
        return logits.argmax(1)

    def fit(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        epochs: int = 20,
        batch_size: int = 256,
        device: torch.device | None = None,
    ) -> list[dict]:
        device = device or torch.device("cpu")
        self.to(device)
        history = []

        # Greedy layer-wise training (local CE on each layer)
        h_train = x.to(device)
        y = y.to(device)

        for li, layer in enumerate(self.layers):
            opt = Adam(layer.parameters(), lr=self.lr)
            loader = DataLoader(
                TensorDataset(h_train.detach(), y),
                batch_size=batch_size,
                shuffle=True,
            )
            print(f"  training competitive FF layer {li}...")
            for epoch in range(1, epochs + 1):
                layer.train()
                total = 0.0
                for xb, yb in loader:
                    opt.zero_grad()
                    h = layer(xb)
                    logits = layer.goodness_logits(h)
                    loss = F.cross_entropy(logits, yb)
                    loss.backward()
                    opt.step()
                    total += loss.item() * xb.size(0)
                if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                    print(f"    layer {li} epoch {epoch:02d} loss={total/len(y):.4f}")

            with torch.no_grad():
                h_train = layer(h_train).detach()

        return history
