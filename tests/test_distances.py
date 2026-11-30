"""Tests for the three distance functions."""

import numpy as np
import pytest

from knn_mnist.distances import no_loops, one_loop, two_loops

ALL_VERSIONS = [two_loops, one_loop, no_loops]


@pytest.mark.parametrize("distance", ALL_VERSIONS)
def test_known_distance(distance):
    a = np.array([[0, 0]], dtype=np.float32)
    b = np.array([[3, 4]], dtype=np.float32)
    assert distance(a, b)[0, 0] == pytest.approx(5.0)


@pytest.mark.parametrize("distance", ALL_VERSIONS)
def test_output_shape_is_test_by_train(distance):
    test = np.zeros((3, 5), dtype=np.float32)
    train = np.zeros((7, 5), dtype=np.float32)
    assert distance(test, train).shape == (3, 7)


@pytest.mark.parametrize("distance", ALL_VERSIONS)
def test_identical_images_are_zero_apart(distance):
    # The no-loop version can round to a tiny negative before the square
    # root; clipping must stop that becoming nan.
    rng = np.random.default_rng(1)
    images = rng.integers(0, 256, (4, 784)).astype(np.float32)
    d = distance(images, images)
    assert not np.isnan(d).any()
    assert np.allclose(np.diag(d), 0, atol=1.0)


def test_all_versions_agree_on_random_images():
    rng = np.random.default_rng(0)
    train = rng.integers(0, 256, (200, 784)).astype(np.float32)
    test = rng.integers(0, 256, (10, 784)).astype(np.float32)
    expected = two_loops(test, train)
    assert np.allclose(one_loop(test, train), expected, rtol=1e-5)
    # Looser tolerance: the |a|² + |b|² − 2a·b expansion loses a little
    # precision in float32.
    assert np.allclose(no_loops(test, train), expected, rtol=1e-4)
