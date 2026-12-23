# MNIST Handwritten Digit Recognition (PyTorch)

[![CI](https://github.com/muftihabib/handwritten-digit-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/muftihabib/handwritten-digit-recognition/actions/workflows/ci.yml) [![Live demo](https://img.shields.io/badge/demo-live-38bdf8)](https://muftihabib.github.io/handwritten-digit-recognition/)

Classify handwritten digits (0–9) from the [MNIST](http://yann.lecun.com/exdb/mnist/) dataset with three PyTorch models of increasing capacity, trained and evaluated through one reproducible pipeline.

| Model | Description | Parameters | Test accuracy |
|-------|-------------|-----------:|--------------:|
| `logreg` | Single linear layer (baseline) | 7,850 | **92.41%** |
| `mlp` | 784 → 32 → 10, ReLU | 25,450 | **95.92%** |
| `cnn` | 2× (Conv + ReLU + MaxPool) → FC 128 → Dropout 0.5 → 10 | 225,034 | **98.95%** |

*Setup: 5 epochs, Adam (lr 1e-3), batch 128, seed 42, CPU. 50k train / 10k validation / 10k test; the test set is used only once, for the final number. The best-validation-accuracy weights are restored before testing. Numbers come from `results/<model>/metrics.json`; a single seed was run, so expect roughly ±0.1–0.2 pt variation across seeds.*

## Results

| Training curves (CNN) | Confusion matrix (CNN) |
|---|---|
| ![curves](results/cnn/training_curves.png) | ![cm](results/cnn/confusion_matrix.png) |

Misclassified test digits are in `results/<model>/misclassified.png`. Per-model plots and metrics are in `results/`.

## Live demo (GitHub Pages)

**https://muftihabib.github.io/handwritten-digit-recognition/** — runs entirely in the browser (the CNN is re-implemented in ~100 lines of dependency-free JavaScript, `docs/mnist.js`, with weights exported by `tools/export_weights.py`). On 300 test digits it agrees with the PyTorch model on every prediction.

## Web demo (Flask, local)

Draw a digit in the browser and get a live prediction with per-class probabilities.

```bash
python webapp/app.py        # then open http://127.0.0.1:5000
```

The pre-trained CNN ships in `models/cnn.pt`. Drawings are preprocessed the way MNIST was built (crop, fit to 20×20, centre by centre of mass) in `src/mnist_dl/preprocess.py`. Feeding 300 real test digits through the `/predict` endpoint as 280×280 PNGs gave 99.3% accuracy.

## Project structure

```
├── src/mnist_dl/
│   ├── data.py      # datasets, normalisation, seeded train/val split
│   ├── models.py    # LogisticRegression, MLP, CNN
│   ├── engine.py    # fit / evaluate / predict loops
│   ├── preprocess.py# canvas drawing -> MNIST-style tensor
│   └── viz.py       # curves, confusion matrix, error gallery
├── docs/            # static in-browser demo (served by GitHub Pages)
├── webapp/          # Flask app + drawing UI
├── tools/           # export_weights.py (PyTorch -> browser)
├── .github/workflows/ # CI tests + Pages deploy
├── models/cnn.pt    # pre-trained weights used by the web app
├── train.py         # CLI entry point
├── tests/           # pytest unit tests
├── notebooks/       # original exploratory notebooks (learning path)
└── results/         # metrics + figures from the runs above
```

## Quick start

```bash
pip install -r requirements.txt
export PYTHONPATH=src          # Windows PowerShell: $env:PYTHONPATH="src"
python train.py --model cnn --epochs 5
python -m pytest tests
```

Options: `--model {logreg,mlp,cnn}`, `--epochs`, `--lr`, `--optimizer {adam,sgd}`, `--batch-size`, `--seed`. MNIST is downloaded automatically; CUDA is used if available.

## Notebooks

- `notebooks/01_logistic_regression.ipynb` — loading MNIST, tensors, softmax, cross-entropy, training a linear classifier from scratch.
- `notebooks/02_mlp_gpu_training.ipynb` — hidden layer + ReLU, moving data/model to GPU, `DeviceDataLoader`.

These are the original learning notebooks (plain SGD, no input normalisation), which is why their accuracies differ from the table above.

## Possible next steps

- Data augmentation (small rotations/shifts) and a learning-rate schedule.
- Multiple seeds with mean ± std reporting.
- Deploy the web demo (e.g. Docker + a free host).
