"""Convert a hand-drawn canvas image into an MNIST-style 28x28 tensor."""
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from .data import MEAN, STD


def to_mnist_tensor(img: Image.Image) -> torch.Tensor | None:
    """White-on-black drawing -> normalised (1, 1, 28, 28) tensor, or None if blank.

    Mirrors how MNIST was built: crop to the digit, fit into a 20x20 box keeping
    aspect ratio, then centre it in 28x28 by its centre of mass.
    """
    a = np.asarray(img.convert("L"), dtype=np.float32)
    ys, xs = np.where(a > 30)
    if len(ys) < 10:
        return None
    crop = Image.fromarray(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8))
    w, h = crop.size
    s = 20.0 / max(w, h)
    crop = crop.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    canvas = np.zeros((28, 28), dtype=np.float32)
    ch, cw = crop.size[1], crop.size[0]
    canvas[(28 - ch) // 2:(28 - ch) // 2 + ch, (28 - cw) // 2:(28 - cw) // 2 + cw] = np.asarray(crop)
    cy, cx = ndimage.center_of_mass(canvas)
    canvas = ndimage.shift(canvas, (14 - cy, 14 - cx), order=1)
    t = torch.from_numpy(canvas / 255.0).clamp(0, 1)
    return ((t - MEAN) / STD).view(1, 1, 28, 28)
