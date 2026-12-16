"""Training loop with early stopping, shared by every PyTorch model in the project.

One epoch:
    for each shuffled training batch:
        logits = model(batch)            forward pass
        loss = cross_entropy(logits, y)  how wrong the predictions are
        loss.backward()                  gradients of the loss for every weight
        clip gradients to grad_clip      LSTMs can produce rare huge gradients
        optimizer.step()                 Adam nudges every weight downhill
    score the validation set

Early stopping: after every epoch, if validation Macro-F1 is the best so far,
a copy of the weights is kept. Training stops once `patience` epochs pass
without improvement, and the best copy is restored. So the returned model is
the epoch that generalised best, not the last one, and the test set plays no
part in choosing it.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score


def to_device(x, device):
    """Move a tensor, or a tuple of tensors (word ids, char ids), to the device."""
    if isinstance(x, (tuple, list)):
        return tuple(t.to(device) for t in x)
    return x.to(device)


@torch.no_grad()
def predict(model: nn.Module, loader, device, return_attention: bool = False):
    """Class probabilities [N, C] (and attention weights per tweet) in loader order."""
    model.eval()
    probs, attns, loss_sum, n = [], [], 0.0, 0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    for ids, lengths, y in loader:
        ids, y = to_device(ids, device), y.to(device)
        if return_attention:
            logits, w = model(ids, lengths, return_attention=True)
            if w is not None:
                attns.extend(row[: int(L)].cpu().numpy() for row, L in zip(w, lengths))
        else:
            logits = model(ids, lengths)
        loss_sum += loss_fn(logits, y).item()
        n += len(y)
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    out = {"proba": np.concatenate(probs), "loss": loss_sum / max(1, n)}
    if return_attention:
        out["attention"] = attns
    return out


def train_model(model: nn.Module, loaders: dict, device, *, epochs: int = 15, lr: float = 1e-3,
                weight_decay: float = 0.0, grad_clip: float = 1.0, patience: int = 3,
                verbose: bool = True):
    """Train with early stopping on validation Macro-F1. Returns (best model, history list)."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    y_val = np.concatenate([y.numpy() for _, _, y in loaders["val"]])

    best_f1, best_state, best_epoch, waited = -1.0, None, 0, 0
    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for ids, lengths, y in loaders["train"]:
            ids, y = to_device(ids, device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(ids, lengths), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            total += loss.item() * len(y)
            n += len(y)

        val = predict(model, loaders["val"], device)
        val_f1 = f1_score(y_val, val["proba"].argmax(1), average="macro")
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val["loss"],
                        "val_macro_f1": val_f1, "seconds": time.time() - t0})

        improved = val_f1 > best_f1
        if improved:
            best_f1, best_epoch, waited = val_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
        if verbose:
            mark = " *" if improved else ""
            print(f"  epoch {epoch:2d}  train loss {total / n:.3f}  val loss {val['loss']:.3f}  "
                  f"val Macro-F1 {val_f1 * 100:5.2f}  ({time.time() - t0:.0f}s){mark}")
        if waited >= patience:
            if verbose:
                print(f"  early stop: no improvement for {patience} epochs; best epoch {best_epoch}")
            break

    model.load_state_dict(best_state)
    return model, history
