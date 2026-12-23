"""Flask app: draw a digit in the browser, get a live CNN prediction.

Run from the project root:  python webapp/app.py
"""
import base64
import io
import sys
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mnist_dl.models import CNN  # noqa: E402
from mnist_dl.preprocess import to_mnist_tensor  # noqa: E402

WEIGHTS = ROOT / "models" / "cnn.pt"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # reject oversized uploads

model = CNN()
if not WEIGHTS.exists():
    raise SystemExit(f"Missing {WEIGHTS}. Train first:  python train.py --model cnn")
model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
model.eval()


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    data = (request.get_json(silent=True) or {}).get("image", "")
    try:
        img = Image.open(io.BytesIO(base64.b64decode(data.split(",", 1)[-1])))
        img.load()
    except Exception:
        return jsonify(error="Invalid image"), 400
    x = to_mnist_tensor(img)
    if x is None:
        return jsonify(error="Draw a digit first"), 400
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    return jsonify(prediction=int(probs.argmax()), probabilities=[round(p, 4) for p in probs.tolist()])


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
