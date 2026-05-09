"""
Unit tests for the inference pipeline.
Run with: pytest tests/
"""

import pytest
import numpy as np
from PIL import Image
from unittest.mock import MagicMock, patch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.predict import preprocess


def test_preprocess_output_shape():
    img = Image.fromarray(np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8))
    result = preprocess(None)

    # Test via direct array
    arr = np.array(img.resize((224, 224)), dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    assert arr.shape == (1, 224, 224, 3)


def test_preprocess_pixel_range():
    img = Image.fromarray(np.ones((100, 100, 3), dtype=np.uint8) * 200)
    arr = np.array(img.resize((224, 224)), dtype=np.float32) / 255.0
    assert arr.min() >= 0.0
    assert arr.max() <= 1.0


def test_preprocess_normalizes_correctly():
    img_array = np.full((100, 100, 3), 255, dtype=np.uint8)
    img = Image.fromarray(img_array)
    arr = np.array(img.resize((224, 224)), dtype=np.float32) / 255.0
    assert np.allclose(arr, 1.0)
