"""Data loading with a reproducible train/validation split."""
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import MNIST

MEAN, STD = 0.1307, 0.3081  # MNIST training-set statistics

TRANSFORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])


def get_loaders(root="data", batch_size=128, val_size=10_000, seed=42, num_workers=0):
    """Return (train_loader, val_loader, test_loader). Test set is never used for tuning."""
    full = MNIST(root, train=True, download=True, transform=TRANSFORM)
    test = MNIST(root, train=False, download=True, transform=TRANSFORM)
    gen = torch.Generator().manual_seed(seed)
    train, val = random_split(full, [len(full) - val_size, val_size], generator=gen)
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return (
        DataLoader(train, batch_size, shuffle=True, **kw),
        DataLoader(val, batch_size * 2, **kw),
        DataLoader(test, batch_size * 2, **kw),
    )
