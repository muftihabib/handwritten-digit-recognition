"""Training and evaluation loops."""
from typing import Dict, List

import torch
import torch.nn.functional as F


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device) -> Dict[str, float]:
    """Return sample-weighted loss and accuracy over a loader."""
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += F.cross_entropy(out, y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        n += y.size(0)
    return {"loss": loss_sum / n, "acc": correct / n}


@torch.no_grad()
def predict_all(model, loader, device):
    """Return (labels, predictions) tensors for a loader."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys), torch.cat(ps)


def fit(model, train_loader, val_loader, device, epochs=5, lr=1e-3, optimizer="adam",
        verbose=True) -> List[Dict[str, float]]:
    """Train and return per-epoch history. Restores the best-val-accuracy weights at the end."""
    opt_cls = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[optimizer]
    opt = opt_cls(model.parameters(), lr=lr)
    history, best_acc, best_state = [], -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * y.size(0)
            n += y.size(0)
        val = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": run_loss / n, "val_loss": val["loss"], "val_acc": val["acc"]}
        history.append(row)
        if val["acc"] > best_acc:
            best_acc = val["acc"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"Epoch {epoch:02d}/{epochs} | train_loss {row['train_loss']:.4f} | "
                  f"val_loss {row['val_loss']:.4f} | val_acc {row['val_acc']:.4f}")
    model.load_state_dict(best_state)
    return history
