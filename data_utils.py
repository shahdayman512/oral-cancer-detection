"""
Data utility functions for the Oral Cancer Detection pipeline.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
SEED       = 42


def count_images(directory):
    counts = {}
    directory = Path(directory)
    for cls in os.listdir(directory):
        cls_path = directory / cls
        if cls_path.is_dir():
            counts[cls] = len([f for f in cls_path.iterdir() if f.is_file()])
    return counts


def get_generators(train_dir, val_dir, test_dir, img_size=IMG_SIZE, batch_size=BATCH_SIZE):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.15,
        brightness_range=[0.8, 1.2],
        shear_range=0.1,
        fill_mode="nearest"
    )
    val_test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        train_dir, target_size=img_size, batch_size=batch_size,
        class_mode="binary", shuffle=True, seed=SEED
    )
    val_gen = val_test_datagen.flow_from_directory(
        val_dir, target_size=img_size, batch_size=batch_size,
        class_mode="binary", shuffle=False
    )
    test_gen = val_test_datagen.flow_from_directory(
        test_dir, target_size=img_size, batch_size=batch_size,
        class_mode="binary", shuffle=False
    )

    return train_gen, val_gen, test_gen


def analyze_image_sizes(data_dir, max_images=300):
    widths, heights = [], []
    data_dir = Path(data_dir)

    for cls_path in data_dir.iterdir():
        if not cls_path.is_dir():
            continue
        for img_path in list(cls_path.glob("*.*"))[:max_images // 2]:
            try:
                w, h = Image.open(img_path).size
                widths.append(w)
                heights.append(h)
            except Exception:
                continue

    stats = {
        "width_mean":  round(float(np.mean(widths)), 1),
        "width_std":   round(float(np.std(widths)), 1),
        "height_mean": round(float(np.mean(heights)), 1),
        "height_std":  round(float(np.std(heights)), 1),
        "total_images": len(widths)
    }
    return stats
