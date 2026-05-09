"""
Standalone inference script.
Usage:
    python src/predict.py --image path/to/image.jpg --model models/oral_cancer_best_model.keras
"""

import argparse
import json
import numpy as np
from pathlib import Path
from PIL import Image
import tensorflow as tf

IMG_SIZE = (224, 224)


def load_artifacts(model_path, metadata_path):
    model = tf.keras.models.load_model(model_path)
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    return model, metadata


def preprocess(image_path):
    img = Image.open(image_path).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_single(image_path, model_path="models/oral_cancer_best_model.keras",
                   metadata_path="models/model_metadata.json"):
    model, metadata = load_artifacts(model_path, metadata_path)

    threshold     = metadata.get("optimal_threshold", 0.5)
    class_indices = metadata["class_indices"]
    idx_to_class  = {v: k for k, v in class_indices.items()}

    img_array       = preprocess(image_path)
    proba           = float(model.predict(img_array, verbose=0)[0][0])
    predicted_idx   = int(proba >= threshold)
    predicted_label = idx_to_class[predicted_idx]
    confidence      = proba if predicted_idx == 1 else 1 - proba

    result = {
        "image":           str(image_path),
        "prediction":      predicted_label,
        "confidence":      round(confidence, 4),
        "raw_probability": round(proba, 4),
        "threshold":       threshold
    }

    print(f"\nImage      : {image_path}")
    print(f"Prediction : {predicted_label}")
    print(f"Confidence : {confidence:.2%}")
    print(f"Raw Prob   : {proba:.4f}")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Oral Cancer Detection — Inference")
    parser.add_argument("--image",    type=str, required=True,                             help="Path to input image")
    parser.add_argument("--model",    type=str, default="models/oral_cancer_best_model.keras", help="Path to saved model")
    parser.add_argument("--metadata", type=str, default="models/model_metadata.json",     help="Path to metadata JSON")
    args = parser.parse_args()

    predict_single(args.image, args.model, args.metadata)
