"""Train and evaluate an MNIST classifier.

Example:  python train.py --model cnn --epochs 5
"""
import argparse
import json
from pathlib import Path

import torch

from mnist_dl.data import get_loaders
from mnist_dl.engine import evaluate, fit, get_device, predict_all, set_seed
from mnist_dl.models import MODELS, build_model
from mnist_dl.viz import plot_confusion, plot_errors, plot_history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=sorted(MODELS), default="cnn")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="results")
    a = p.parse_args()

    set_seed(a.seed)
    device = get_device()
    train_l, val_l, test_l = get_loaders(a.data_dir, a.batch_size, seed=a.seed)
    model = build_model(a.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model={a.model} params={n_params:,} device={device}")

    history = fit(model, train_l, val_l, device, a.epochs, a.lr, a.optimizer)
    test = evaluate(model, test_l, device)
    print(f"TEST  loss {test['loss']:.4f} | acc {test['acc']:.4f}")

    out = Path(a.out_dir) / a.model
    out.mkdir(parents=True, exist_ok=True)
    y, yhat = predict_all(model, test_l, device)
    plot_history(history, out / "training_curves.png")
    plot_confusion(y.numpy(), yhat.numpy(), out / "confusion_matrix.png")
    plot_errors(test_l.dataset, y, yhat, out / "misclassified.png")
    (out / "metrics.json").write_text(json.dumps(
        {"model": a.model, "params": n_params, "epochs": a.epochs, "lr": a.lr,
         "optimizer": a.optimizer, "seed": a.seed,
         "test_loss": test["loss"], "test_acc": test["acc"], "history": history}, indent=2))
    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), f"checkpoints/{a.model}.pt")


if __name__ == "__main__":
    main()
