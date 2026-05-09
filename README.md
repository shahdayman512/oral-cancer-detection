---
title: Oral Cancer Detection
emoji: 🔬
colorFrom: red
colorTo: blue
sdk: gradio
sdk_version: "4.x"
app_file: app.py
pinned: false
license: mit
---

# Oral Cancer Detection — Computer Vision

A deep learning system for binary classification of oral tissue images as **Cancerous** or **Non-Cancerous**.

## Dataset

[Oral Cancer Images for Classification](https://www.kaggle.com/datasets/muhammadatef/oral-cancer-images-for-classification) from Kaggle — containing labeled oral tissue images across two classes.

## Models

Two architectures are trained and compared:

- **Custom CNN** — 4-block convolutional network built from scratch with BatchNorm and Dropout regularization.
- **EfficientNetB0** — Transfer learning from ImageNet weights, fine-tuned in two phases (frozen backbone → partial unfreeze).

## How to Use

1. Upload an oral tissue image using the file uploader.
2. Click **Run Detection**.
3. The app returns the predicted class, confidence score, probability bar chart, and a confidence gauge.

## Pipeline Steps

1. EDA and class distribution analysis
2. Data augmentation (rotation, flip, zoom, brightness)
3. Class imbalance handling via weighted loss
4. Custom CNN baseline training with EarlyStopping and ReduceLROnPlateau
5. EfficientNetB0 transfer learning — Phase 1 (frozen) + Phase 2 (fine-tuning)
6. Evaluation: Accuracy, F1, ROC-AUC, Confusion Matrix, Precision-Recall
7. Grad-CAM visualizations for model interpretability
8. Threshold optimization for clinical sensitivity/specificity trade-off
9. Model export (Keras + SavedModel)

## Disclaimer

This tool is intended for **research and educational purposes only**. It is not a substitute for professional medical diagnosis or clinical evaluation.
