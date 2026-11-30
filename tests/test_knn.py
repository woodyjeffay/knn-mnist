"""Tests for kNN prediction and accuracy, on hand-made distance grids."""

import numpy as np
import pytest

from knn_mnist.knn import accuracy, predict


def test_k1_picks_label_of_single_nearest():
    dists = np.array([[5.0, 1.0, 9.0],
                      [2.0, 8.0, 0.5]])
    y_train = np.array([3, 7, 4])
    assert predict(dists, y_train, k=1).tolist() == [7, 4]


def test_majority_vote_wins():
    # The three nearest are labelled 7, 7, 2; the far one (label 2) is ignored.
    dists = np.array([[1.0, 2.0, 3.0, 99.0]])
    y_train = np.array([7, 2, 7, 2])
    assert predict(dists, y_train, k=3).tolist() == [7]


def test_tie_goes_to_smaller_digit():
    # Two neighbours, one 8 and one 3: argmax picks the first maximum.
    dists = np.array([[1.0, 2.0]])
    y_train = np.array([8, 3])
    assert predict(dists, y_train, k=2).tolist() == [3]


def test_predict_returns_one_integer_per_test_image():
    dists = np.random.default_rng(0).random((5, 20))
    y_train = np.arange(20) % 10
    preds = predict(dists, y_train, k=3)
    assert preds.shape == (5,)
    assert preds.dtype == np.int64


def test_accuracy_is_fraction_correct():
    assert accuracy(np.array([1, 2, 3]), np.array([1, 2, 0])) == pytest.approx(2 / 3)


def test_classify_in_batches_matches_one_big_grid(monkeypatch):
    import knn_mnist.knn as knn
    from knn_mnist.distances import no_loops

    rng = np.random.default_rng(0)
    train = rng.random((100, 20)).astype(np.float32)
    y_train = rng.integers(0, 10, 100)
    test = rng.random((25, 20)).astype(np.float32)

    monkeypatch.setattr(knn, "BATCH", 10)       # force three batches: 10, 10, 5
    batched = knn.classify(test, train, y_train, k=3)
    whole = predict(no_loops(test, train), y_train, k=3)
    assert batched.tolist() == whole.tolist()
