"""Convolutional Forward-Forward network (Hinton, 2022, "The Forward-Forward Algorithm").

Extends the MLP Forward-Forward from the andrei-clear-text branch
(src/models/forward_forward.py, adapted from mpezeshki/pytorch_forward_forward)
to convolutional layers:

* Label embedding: the one-hot label is appended to the input as n_classes
  constant feature maps (works for any number of classes, e.g. CIFAR-100).
  Because the maps are constant, their convolution is computed as a per-class
  bias map (see FFConvLayer), which is mathematically identical and much cheaper.
  With ``label_every_layer=True`` it is also appended to the input of every
  later layer, so deeper layers still know which label is being tested.
* Each layer is conv3x3 -> ReLU -> maxpool and owns a local objective on its
  "goodness" g = mean(h^2): high for positive data (image + true label) and low
  for negative data (image + wrong label). Gradients never cross layers: every
  layer gets a detached input.
* Between layers the activity is normalized (mean square = 1 per sample), so
  the next layer cannot read the previous goodness, only its direction (as in
  the MLP version).
* Negatives: ``hard`` picks, per batch, a wrong label sampled from the model's
  own goodness over ``n_candidates`` random wrong labels (Hinton's hard
  negative idea, made cheap for 100 classes); ``random`` picks any wrong label.
* Prediction: run the image with every label and pick the label with the
  highest goodness summed over layers.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def label_maps(y: torch.Tensor, n_classes: int, side: int) -> torch.Tensor:
    """One-hot labels as [B, n_classes, side, side] constant maps."""
    return F.one_hot(y, n_classes).float()[:, :, None, None].expand(-1, -1, side, side)


def normalize(h: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Scale every sample so its mean squared activity is 1 (removes goodness)."""
    return h / (h.pow(2).mean(dim=(1, 2, 3), keepdim=True) + eps).sqrt()


class FFConvLayer(nn.Module):
    """conv3x3 -> ReLU -> maxpool over [image channels | n_label one-hot label maps].

    The label maps are spatially constant, so their convolution is a per-class bias map
    B[c] = conv(ones, W_label[:, c]). It is computed once per forward call (not once per image)
    and then indexed by label. The result is identical to concatenating the maps, but it
    never builds [B, n_label, H, W] tensors, which matters for CIFAR-100.
    """

    def __init__(self, c_in: int, c_out: int, n_label: int = 0):
        super().__init__()
        self.c_in, self.n_label = c_in, n_label
        self.conv = nn.Conv2d(c_in + n_label, c_out, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)

    def image_conv(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.conv.weight[:, :self.c_in], self.conv.bias, padding=1)

    def label_bias(self, side: int) -> torch.Tensor:
        """[n_label, c_out, side, side]: what each one-hot label map adds to the conv output."""
        w = self.conv.weight[:, self.c_in:]                      # [c_out, n_label, 3, 3]
        k = w.transpose(0, 1).reshape(-1, 1, *w.shape[2:])      # [n_label*c_out, 1, 3, 3]
        ones = w.new_ones(1, 1, side, side)
        return F.conv2d(ones, k, padding=1).view(self.n_label, -1, side, side)

    def finish(self, pre: torch.Tensor, y: torch.Tensor | None, bias: torch.Tensor | None = None):
        if self.n_label:
            bias = self.label_bias(pre.shape[-1]) if bias is None else bias
            pre = pre + bias[y]
        return self.pool(F.relu(pre))

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        return self.finish(self.image_conv(x), y)

    @staticmethod
    def goodness(h: torch.Tensor) -> torch.Tensor:
        return h.pow(2).mean(dim=(1, 2, 3))


class FFConvNet(nn.Module):
    def __init__(self, in_ch: int, n_classes: int, side: int,
                 channels: tuple[int, ...] = (64, 128, 256),
                 label_every_layer: bool = True, threshold: float = 2.0,
                 loss: str = "symba", alpha: float = 4.0):
        super().__init__()
        self.n_classes = n_classes
        self.side = side
        self.label_every_layer = label_every_layer
        self.threshold = threshold
        self.loss_type = loss
        self.alpha = alpha
        layers, c, s = [], in_ch, side
        for i, c_out in enumerate(channels):
            extra = n_classes if (i == 0 or label_every_layer) else 0
            layers.append(FFConvLayer(c, c_out, n_label=extra))
            c, s = c_out, s // 2
        self.layers = nn.ModuleList(layers)

    # ------------------------------------------------------------------ forward
    def layer_goodness(self, x: torch.Tensor, y: torch.Tensor, detach: bool = True,
                       first_pre: torch.Tensor | None = None, biases: list | None = None) -> list[torch.Tensor]:
        """Goodness of every layer for (image, label) pairs.

        ``first_pre`` (the label-free first conv output) and ``biases`` (label bias maps)
        can be passed in to reuse them when the same images are scored with many labels.
        """
        gs, h = [], x
        for i, layer in enumerate(self.layers):
            pre = first_pre if (i == 0 and first_pre is not None) else layer.image_conv(h)
            out = layer.finish(pre, y, biases[i] if biases is not None else None)
            gs.append(FFConvLayer.goodness(out))
            h = normalize(out)
            if detach:
                h = h.detach()
        return gs

    @torch.no_grad()
    def goodness_all_labels(self, x: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        """[B, L] summed goodness for each candidate label (default: all classes)."""
        if labels is None:
            labels = torch.arange(self.n_classes, device=x.device).expand(len(x), -1)
        first_pre = self.layers[0].image_conv(x)  # identical for every label
        sides = [self.side // 2 ** i for i in range(len(self.layers))]
        biases = [l.label_bias(s) if l.n_label else None for l, s in zip(self.layers, sides)]
        out = torch.empty(labels.shape, device=x.device)
        for j in range(labels.shape[1]):
            out[:, j] = torch.stack(self.layer_goodness(x, labels[:, j], first_pre=first_pre,
                                                        biases=biases)).sum(0)
        return out

    @torch.no_grad()
    def predict(self, x: torch.Tensor, batch_size: int = 500) -> torch.Tensor:
        self.eval()
        pred = torch.cat([self.goodness_all_labels(x[i:i + batch_size]).argmax(1)
                          for i in range(0, len(x), batch_size)])
        if x.is_cuda:
            torch.cuda.empty_cache()  # return eval buffers, keep cuDNN workspace available
        return pred

    # ------------------------------------------------------------------ training
    def local_loss(self, g_pos: torch.Tensor, g_neg: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "threshold":  # Hinton / Pezeshki
            return (F.softplus(self.threshold - g_pos) + F.softplus(g_neg - self.threshold)).mean()
        # SymBa (Lee & Song, 2023): pushes the pos-neg goodness gap, balanced gradients
        return F.softplus(-self.alpha * (g_pos - g_neg)).mean()

    @torch.no_grad()
    def sample_negative_labels(self, x: torch.Tensor, y: torch.Tensor, mode: str,
                               n_candidates: int) -> torch.Tensor:
        C = self.n_classes
        offsets = torch.randint(1, C, (len(y),), device=y.device)
        if mode == "random" or C == 2:
            return (y + offsets) % C
        k = min(n_candidates, C - 1)
        # k distinct random wrong labels per sample
        cand_off = torch.rand(len(y), C - 1, device=y.device).argsort(1)[:, :k] + 1
        cand = (y[:, None] + cand_off) % C
        g = self.goodness_all_labels(x, cand)
        pick = torch.multinomial(F.softmax(g * self.alpha, dim=1), 1).squeeze(1)
        return cand.gather(1, pick[:, None]).squeeze(1)

    def train_step(self, opt, x, y, neg_mode: str = "hard", n_candidates: int = 9) -> list[float]:
        self.train()
        y_neg = self.sample_negative_labels(x, y, neg_mode, n_candidates)
        g_pos = self.layer_goodness(x, y, detach=True)
        g_neg = self.layer_goodness(x, y_neg, detach=True)
        losses = [self.local_loss(p, n) for p, n in zip(g_pos, g_neg)]
        opt.zero_grad(set_to_none=True)
        sum(losses).backward()  # inputs are detached -> every gradient stays in its layer
        opt.step()
        return [l.item() for l in losses]


@torch.no_grad()
def ff_accuracy(net: FFConvNet, x, y, batch_size: int = 500) -> float:
    return (net.predict(x, batch_size) == y).float().mean().item()


def train_ff_conv(net: FFConvNet, x_tr, y_tr, x_val, y_val, epochs: int = 20, batch_size: int = 128,
                  lr: float = 1e-3, neg_mode: str = "hard", n_candidates: int = 9,
                  eval_every: int = 5, val_subset: int = 2000) -> list[dict]:
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    steps_per_epoch = (len(x_tr) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    history = []
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(x_tr), device=x_tr.device)
        tot = torch.zeros(len(net.layers))
        for i in range(0, len(x_tr), batch_size):
            idx = perm[i:i + batch_size]
            tot += torch.tensor(net.train_step(opt, x_tr[idx], y_tr[idx], neg_mode, n_candidates)) * len(idx)
            sched.step()
        rec = {"epoch": epoch, "layer_losses": [round(v, 4) for v in (tot / len(x_tr)).tolist()]}
        if len(x_val) and (epoch == 1 or epoch % eval_every == 0 or epoch == epochs):
            rec["val_acc"] = ff_accuracy(net, x_val[:val_subset], y_val[:val_subset])
        history.append(rec)
        print("  [FF-CNN] epoch {:3d}  layer_losses={}  val_acc={}".format(
            epoch, rec["layer_losses"], "{:.4f}".format(rec["val_acc"]) if "val_acc" in rec else "-"))
    return history
