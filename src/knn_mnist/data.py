"""Load MNIST from the raw IDX files as NumPy arrays."""

from pathlib import Path
import numpy as np

DATA_DIR = Path("data")

FILES = {
    "train_images": "train-images.idx3-ubyte",
    "train_labels": "train-labels.idx1-ubyte",
    "test_images":  "t10k-images.idx3-ubyte",
    "test_labels":  "t10k-labels.idx1-ubyte",
}

IMAGE_MAGIC = 2051
LABEL_MAGIC = 2049

def parse_idx(raw: bytes) -> np.ndarray:
    """Turn the bytes of an IDX file into an array.

    Images come back as (n, 784) uint8; labels as (n,) uint8.
    """
    magic = int(np.frombuffer(raw, dtype=">u4", count=1)[0])

    if magic == IMAGE_MAGIC:
        _, n, rows, cols = np.frombuffer(raw, dtype=">u4", count=4)
        data = np.frombuffer(raw, dtype=np.uint8, offset=16)
        expected = n * rows * cols
        shape = (n, rows * cols)
    elif magic == LABEL_MAGIC:
        _, n = np.frombuffer(raw, dtype=">u4", count=2)
        data = np.frombuffer(raw, dtype=np.uint8, offset=8)
        expected = n
        shape = (n,)
    else:
        raise ValueError(f"Not an IDX image or label file (magic number {magic})")

    if data.size != expected:
        raise ValueError(f"Expected {expected} values, found {data.size}")
    return data.reshape(shape)


def load_mnist(data_dir: Path = DATA_DIR):
    """Return X_train, y_train, X_test, y_test."""
    def read(key):
        return parse_idx((data_dir / FILES[key]).read_bytes())

    X_train = read("train_images").astype(np.float32)
    y_train = read("train_labels").astype(np.int64)
    X_test = read("test_images").astype(np.float32)
    y_test = read("test_labels").astype(np.int64)
    return X_train, y_train, X_test, y_test