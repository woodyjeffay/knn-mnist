"""k-nearest neighbours on MNIST, in one file.

Loads and parses the raw IDX files, computes distances with the no-loop
method, finds each test image's k nearest training images, votes, and prints
the results.

Run from the project's top folder:

    python knn_all.py                  # all 10,000 test images, k = 3
    python knn_all.py --k 5            # a different k
    python knn_all.py --n-test 1000    # fewer test images, for a quicker run
"""

import argparse
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- settings

DATA_DIR = Path("data")

FILES = {
    "train_images": "train-images.idx3-ubyte",
    "train_labels": "train-labels.idx1-ubyte",
    "test_images":  "t10k-images.idx3-ubyte",
    "test_labels":  "t10k-labels.idx1-ubyte",
}

IMAGE_MAGIC = 2051
LABEL_MAGIC = 2049

# Test images are processed this many at a time, so the distance grid never
# holds more than BATCH × 60,000 numbers (about 120 MB) at once.
BATCH = 500


# ---------------------------------------------------------------- 1. load the data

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
    """Return X_train, y_train, X_test, y_test.

    Images are converted to float32: in uint8, 3 - 5 wraps round to 254,
    which would silently corrupt every distance.
    """
    def read(key):
        return parse_idx((data_dir / FILES[key]).read_bytes())

    X_train = read("train_images").astype(np.float32)
    y_train = read("train_labels").astype(np.int64)
    X_test = read("test_images").astype(np.float32)
    y_test = read("test_labels").astype(np.int64)
    return X_train, y_train, X_test, y_test


# ---------------------------------------------------------------- 2. distances

def no_loops(test: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Distance from every test image to every training image, as an
    (n_test, n_train) grid, using |a-b|² = |a|² + |b|² - 2a·b."""
    test_sq = np.sum(test ** 2, axis=1)[:, None]      # (n_test, 1)
    train_sq = np.sum(train ** 2, axis=1)[None, :]    # (1, n_train)
    cross = test @ train.T                            # (n_test, n_train)
    sq_dists = test_sq + train_sq - 2 * cross
    # Rounding can leave tiny negatives; clip before the square root.
    return np.sqrt(np.maximum(sq_dists, 0))


# ---------------------------------------------------------------- 3. k nearest and vote

def predict(dists: np.ndarray, y_train: np.ndarray, k: int = 3) -> np.ndarray:
    """Predict a label for each test image (each row of dists).

    Ties go to the smaller digit (argmax picks the first maximum).
    """
    # argpartition finds the k smallest in each row without sorting all
    # 60,000; much faster than argsort, and the vote doesn't need them in order.
    nearest = np.argpartition(dists, k, axis=1)[:, :k]    # (n_test, k) positions
    labels = y_train[nearest]                             # (n_test, k) digits
    predictions = np.zeros(dists.shape[0], dtype=np.int64)
    for i, row in enumerate(labels):
        predictions[i] = np.bincount(row, minlength=10).argmax()
    return predictions


def classify(test, train, y_train, k):
    """Predict every test image, a batch at a time."""
    predictions = []
    for start in range(0, len(test), BATCH):
        dists = no_loops(test[start:start + BATCH], train)
        predictions.append(predict(dists, y_train, k))
    return np.concatenate(predictions)


def accuracy(predictions: np.ndarray, y_true: np.ndarray) -> float:
    """Fraction of predictions that match the true labels."""
    return float(np.mean(predictions == y_true))


# ---------------------------------------------------------------- 4. run and print

def main():
    parser = argparse.ArgumentParser(description="k-nearest neighbours on MNIST")
    parser.add_argument("--k", type=int, default=3, help="neighbours that vote (default 3)")
    parser.add_argument("--n-test", type=int, default=10_000,
                        help="how many test images to classify (default all 10,000)")
    args = parser.parse_args()

    start = time.perf_counter()
    X_train, y_train, X_test, y_test = load_mnist()
    X_test, y_test = X_test[:args.n_test], y_test[:args.n_test]
    print(f"Loaded {len(X_train):,} training and {len(X_test):,} test images "
          f"in {time.perf_counter() - start:.1f} s")

    start = time.perf_counter()
    preds = classify(X_test, X_train, y_train, args.k)
    seconds = time.perf_counter() - start

    correct = int(np.sum(preds == y_test))
    print(f"\nk = {args.k}")
    print(f"Accuracy: {accuracy(preds, y_test):.2%} "
          f"({correct:,} of {len(y_test):,} correct) in {seconds:.1f} s")

    print("\nBy digit:")
    for digit in range(10):
        mask = y_test == digit
        print(f"  {digit}   {accuracy(preds[mask], y_test[mask]):.2%}   "
              f"({int(mask.sum()):,} images)")

    wrong = np.flatnonzero(preds != y_test)[:5]
    if len(wrong):
        print("\nFirst few mistakes (test image: true -> predicted):")
        for i in wrong:
            print(f"  #{i}: {y_test[i]} -> {preds[i]}")


if __name__ == "__main__":
    main()
