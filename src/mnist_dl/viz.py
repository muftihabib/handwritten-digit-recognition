"""Plotting helpers."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def plot_history(history, path):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], "-o", label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], "-o", label="validation")
    ax[0].set(xlabel="epoch", ylabel="loss", title="Loss"); ax[0].legend()
    ax[1].plot(ep, [h["val_acc"] for h in history], "-o", color="tab:green")
    ax[1].set(xlabel="epoch", ylabel="accuracy", title="Validation accuracy")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_confusion(y_true, y_pred, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_errors(dataset, y_true, y_pred, path, n=16):
    idx = np.where(np.asarray(y_true) != np.asarray(y_pred))[0][:n]
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.6))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(dataset[i][0][0], cmap="gray")
        ax.set_title(f"T:{int(y_true[i])} P:{int(y_pred[i])}", fontsize=9)
    fig.suptitle("Misclassified test digits (T=true, P=predicted)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
