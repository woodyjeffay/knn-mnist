"""Tests for the IDX parser and loader, using tiny hand-built files."""

import numpy as np
import pytest

from knn_mnist.data import FILES, load_mnist, parse_idx


def image_bytes(images: np.ndarray) -> bytes:
    """Build an IDX image file from an (n, rows, cols) uint8 array."""
    n, rows, cols = images.shape
    header = np.array([2051, n, rows, cols], dtype=">u4").tobytes()
    return header + images.astype(np.uint8).tobytes()


def label_bytes(labels: np.ndarray) -> bytes:
    """Build an IDX label file from an (n,) uint8 array."""
    header = np.array([2049, len(labels)], dtype=">u4").tobytes()
    return header + labels.astype(np.uint8).tobytes()


def test_parse_idx_reads_images_as_flat_rows():
    images = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)    # 2 images of 2×2
    result = parse_idx(image_bytes(images))
    assert result.shape == (2, 4)
    assert result[1].tolist() == [4, 5, 6, 7]


def test_parse_idx_reads_labels():
    result = parse_idx(label_bytes(np.array([7, 2, 1])))
    assert result.tolist() == [7, 2, 1]


def test_parse_idx_rejects_wrong_magic_number():
    raw = np.array([1234, 1], dtype=">u4").tobytes() + bytes([0])
    with pytest.raises(ValueError, match="magic"):
        parse_idx(raw)


def test_parse_idx_rejects_truncated_file():
    images = np.zeros((2, 2, 2), dtype=np.uint8)
    raw = image_bytes(images)[:-1]                             # drop the last pixel
    with pytest.raises(ValueError, match="Expected"):
        parse_idx(raw)


def test_load_mnist_returns_float_images_and_int_labels(tmp_path):
    images = np.arange(12, dtype=np.uint8).reshape(3, 2, 2)
    labels = np.array([0, 5, 9])
    for key in ("train_images", "test_images"):
        (tmp_path / FILES[key]).write_bytes(image_bytes(images))
    for key in ("train_labels", "test_labels"):
        (tmp_path / FILES[key]).write_bytes(label_bytes(labels))

    X_train, y_train, X_test, y_test = load_mnist(tmp_path)

    assert X_train.shape == (3, 4) and X_train.dtype == np.float32
    assert y_train.tolist() == [0, 5, 9] and y_train.dtype == np.int64
    assert X_test.shape == (3, 4)
    assert y_test.shape == (3,)


def test_float_conversion_avoids_uint8_wraparound(tmp_path):
    # In uint8, 3 - 5 wraps round to 254. After loading it should be -2.
    images = np.array([[[3]], [[5]]], dtype=np.uint8)
    labels = np.array([0, 1])
    for key in ("train_images", "test_images"):
        (tmp_path / FILES[key]).write_bytes(image_bytes(images))
    for key in ("train_labels", "test_labels"):
        (tmp_path / FILES[key]).write_bytes(label_bytes(labels))

    X_train, _, _, _ = load_mnist(tmp_path)
    assert X_train[0, 0] - X_train[1, 0] == -2
