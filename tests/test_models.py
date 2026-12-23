import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mnist_dl.engine import evaluate, fit  # noqa: E402
from mnist_dl.models import MODELS, build_model  # noqa: E402


@pytest.mark.parametrize("name", sorted(MODELS))
def test_output_shape(name):
    out = build_model(name)(torch.randn(4, 1, 28, 28))
    assert out.shape == (4, 10)


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("nope")


def test_fit_learns_on_tiny_data():
    torch.manual_seed(0)
    x = torch.randn(64, 1, 28, 28)
    y = torch.randint(0, 10, (64,))
    loader = [(x, y)]
    model = build_model("mlp")
    before = evaluate(model, loader, "cpu")["loss"]
    fit(model, loader, loader, "cpu", epochs=30, lr=1e-2, verbose=False)
    assert evaluate(model, loader, "cpu")["loss"] < before


def test_preprocess_and_blank():
    import numpy as np
    from PIL import Image
    from mnist_dl.preprocess import to_mnist_tensor

    assert to_mnist_tensor(Image.new("L", (280, 280))) is None
    a = np.zeros((280, 280), dtype=np.uint8)
    a[60:220, 120:160] = 255  # a thick vertical bar, like a "1"
    t = to_mnist_tensor(Image.fromarray(a))
    assert t.shape == (1, 1, 28, 28)
