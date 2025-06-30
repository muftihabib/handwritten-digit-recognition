# Deep-Learning

# ✍️ MNIST Handwritten Digit Recognition

This deep learning project classifies handwritten digits (0–9) using the MNIST dataset. It utilizes a Convolutional Neural Network (CNN) built in Python with TensorFlow/Keras to achieve high accuracy in digit recognition.

---

## 📌 About

Handwritten digit recognition is a classic problem in the field of image processing and deep learning. This project implements a CNN model to identify digits written by humans, trained on the MNIST dataset, which consists of 70,000 grayscale images (28x28 pixels) of digits from 0 to 9.

This project is ideal for beginners to deep learning and showcases key steps in building, training, and evaluating CNNs for image classification tasks.

---

## 🎯 Objective

To develop a neural network that accurately classifies images of handwritten digits into one of ten classes (0–9) with minimal preprocessing and high performance.

---

## 🧠 Model Architecture

The CNN model consists of the following layers:

- Input Layer: 28x28 grayscale image
- Conv2D Layer (32 filters, 3x3 kernel) + ReLU
- MaxPooling2D (2x2)
- Conv2D Layer (64 filters, 3x3 kernel) + ReLU
- MaxPooling2D (2x2)
- Flatten Layer
- Dense Layer (128 neurons) + ReLU
- Dropout (0.5)
- Output Layer (10 neurons) + Softmax

> Optimizer: Adam | Loss: Categorical Crossentropy | Metrics: Accuracy

---

## 📊 Dataset - MNIST

- 60,000 training images
- 10,000 testing images
- Each image is 28×28 pixels, grayscale
- Labels range from 0 to 9

> Downloaded automatically using `keras.datasets.mnist`

---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/mnist-digit-recognition.git
   cd mnist-digit-recognition

