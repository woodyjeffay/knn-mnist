"""Turn distances into kNN predictions."""

import numpy as np

from knn_mnist.distances import no_loops

# Test images are processed this many at a time, so the distance grid never
# holds more than BATCH × 60,000 numbers (about 120 MB) at once.
BATCH = 500


def predict(dists: np.ndarray, y_train: np.ndarray, k: int = 3) -> np.ndarray:
    """Predict a label for each test image (each row of dists).

    dists: (n_test, n_train); y_train: (n_train,). Returns (n_test,).
    Ties go to the smaller digit (argmax picks the first maximum).
    """
    # Positions of the k smallest distances in each row. argpartition finds
    # them without sorting the whole row; the vote doesn't need them in order.
    nearest = np.argpartition(dists, k - 1, axis=1)[:, :k]  # (n_test, k)
    labels = y_train[nearest]                              # (n_test, k)

    # One slot per test image, filled with the predicted digit below
    predictions = np.zeros(dists.shape[0], dtype=np.int64)
    for i, row in enumerate(labels):
        # Count votes for each digit 0–9 and store the most common
        predictions[i] = np.bincount(row, minlength=10).argmax()
    return predictions


def classify(test: np.ndarray, train: np.ndarray, y_train: np.ndarray, k: int = 3) -> np.ndarray:
    """Predict every test image, computing distances a batch at a time."""
    predictions = []
    for start in range(0, len(test), BATCH):
        dists = no_loops(test[start:start + BATCH], train)
        predictions.append(predict(dists, y_train, k))
    return np.concatenate(predictions)


def accuracy(predictions: np.ndarray, y_true: np.ndarray) -> float:
    """Fraction of predictions that match the true labels."""
    return float(np.mean(predictions == y_true))
