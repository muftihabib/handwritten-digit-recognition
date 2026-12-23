"""Export models/cnn.pt to docs/weights.bin (float32, little-endian) for the in-browser demo.

Layout (in order): conv1.w(32,1,3,3) conv1.b(32) conv2.w(64,32,3,3) conv2.b(64)
                   fc1.w(128,1600) fc1.b(128) fc2.w(10,128) fc2.b(10)
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mnist_dl.models import CNN  # noqa: E402

m = CNN()
m.load_state_dict(torch.load(ROOT / "models" / "cnn.pt", map_location="cpu"))
sd = m.state_dict()
keys = ["features.0.weight", "features.0.bias", "features.3.weight", "features.3.bias",
        "classifier.1.weight", "classifier.1.bias", "classifier.4.weight", "classifier.4.bias"]
blob = np.concatenate([sd[k].numpy().astype("<f4").ravel() for k in keys])
out = ROOT / "docs" / "weights.bin"
out.write_bytes(blob.tobytes())
print(f"wrote {out} ({blob.size:,} floats, {out.stat().st_size/1024:.0f} KB)")
