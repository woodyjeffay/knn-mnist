"""Tests for the k-sweep helpers."""

import numpy as np

from knn_mnist.distances import no_loops
from knn_mnist.knn import predict
from knn_mnist.tune import nearest_labels, vote


def test_vote_picks_majority_in_each_row():
    labels = np.array([[7, 7, 2],
                       [1, 4, 4]])
    assert vote(labels).tolist() == [7, 4]


def test_vote_tie_goes_to_smaller_digit():
    assert vote(np.array([[8, 3]])).tolist() == [3]


def test_nearest_labels_are_in_distance_order():
    # Training points on a line at 0, 10, 20, 30; the test point sits at 11.
    train = np.array([[0.0], [10.0], [20.0], [30.0]], dtype=np.float32)
    y_train = np.array([0, 1, 2, 3])
    test = np.array([[11.0]], dtype=np.float32)
    assert nearest_labels(test, train, y_train, k_max=3).tolist() == [[1, 2, 0]]


def test_sweep_matches_predict_for_every_k():
    rng = np.random.default_rng(0)
    train = rng.random((300, 20)).astype(np.float32)
    y_train = rng.integers(0, 10, 300)
    test = rng.random((40, 20)).astype(np.float32)

    labels = nearest_labels(test, train, y_train, k_max=9)
    dists = no_loops(test, train)
    for k in range(1, 10):
        assert vote(labels[:, :k]).tolist() == predict(dists, y_train, k=k).tolist()
