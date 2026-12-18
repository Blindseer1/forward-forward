"""Classic backprop CNN.

Uses the same conv body as the Forward-Forward CNN (ff_conv.py), so the only
difference between the two is the learning rule: here the whole network is
trained end-to-end with cross-entropy and backpropagation, plus a linear head.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class BackpropCNN(nn.Module):
    def __init__(self, in_ch: int, n_classes: int, side: int,
                 channels: tuple[int, ...] = (64, 128, 256), dropout: float = 0.3):
        super().__init__()
        blocks, c = [], in_ch
        for c_out in channels:
            blocks.append(conv_block(c, c_out))
            c = c_out
        self.features = nn.Sequential(*blocks)
        feat_side = side // (2 ** len(channels))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c * feat_side * feat_side, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1000) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(x), batch_size):
        correct += (model(x[i:i + batch_size]).argmax(1) == y[i:i + batch_size]).sum().item()
    return correct / len(x)


def train_backprop_cnn(model: BackpropCNN, x_tr, y_tr, x_val, y_val, epochs: int = 20,
                       batch_size: int = 128, lr: float = 1e-3, weight_decay: float = 5e-4,
                       log_every: int = 1) -> list[dict]:
    """Adam + cosine LR schedule. Tensors are expected on the model's device."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = (len(x_tr) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr), device=x_tr.device)
        total = 0.0
        for i in range(0, len(x_tr), batch_size):
            idx = perm[i:i + batch_size]
            loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        rec = {"epoch": epoch, "train_loss": total / len(x_tr)}
        if len(x_val):
            rec["val_acc"] = accuracy(model, x_val, y_val)
        history.append(rec)
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print("  [BP-CNN] epoch {:3d}  loss={:.4f}  val_acc={}".format(
                epoch, rec["train_loss"], "{:.4f}".format(rec["val_acc"]) if "val_acc" in rec else "-"))
    return history
