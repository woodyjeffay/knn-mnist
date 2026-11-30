"""Turn a distance grid into kNN predictions."""

import numpy as np

def predict(dists: np.ndarray, y_train: np.ndarray, k: int = 3) -> np.ndarray:
    """Predict a label for each test image (each row of dists).

    dists: (n_test, n_train); y_train: (n_train,). Returns (n_test,).
    """
    predictions = np.zeros(dists.shape[0], dtype=np.int64)
    for i, row in enumerate(dists):
        nearest = np.argsort(row)[:k]
        labels = y_train[nearest]
        counts = np.bincount(labels, minlength = 10)
        predictions[i] = counts.argmax()
    return predictions

def accuracy(predictions: np.ndarray, y_true: np.ndarray) -> float:
    """Fraction of predictions that match the true labels."""
    return float(np.mean(predictions == y_true))