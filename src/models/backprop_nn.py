"""Standard backprop MLP baselines (PyTorch)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class MLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: list[int] | None = None):
        super().__init__()
        hidden = hidden or [256, 128]
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.2)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CharMLP(nn.Module):
    """Embedding + MLP for next-character prediction from integer context windows."""

    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        context_size: int,
        emb_dim: int = 32,
        hidden: list[int] | None = None,
    ):
        super().__init__()
        hidden = hidden or [256, 128]
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        layers: list[nn.Module] = []
        prev = context_size * emb_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.2)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.fc = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.emb(x).flatten(1))


def train_classifier(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: torch.device | None = None,
) -> dict:
    device = device or torch.device("cpu")
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
        train_loss = total / len(x_train)
        metrics = evaluate_classifier(model, x_test, y_test, device)
        history.append({"epoch": epoch, "train_loss": train_loss, **metrics})
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  epoch {epoch:02d}  loss={train_loss:.4f}  "
                f"acc={metrics['accuracy']:.4f}"
            )
    return {"history": history, "final": history[-1]}


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> dict:
    model.eval()
    preds = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device)
        preds.append(model(xb).argmax(1).cpu())
    pred = torch.cat(preds)
    acc = (pred == y).float().mean().item()
    return {"accuracy": acc}
