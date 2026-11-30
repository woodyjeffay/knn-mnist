"""Three ways to compute the distance from every test image to every training image."""

import numpy as np

def two_loops(test: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Loop over every (test, train) pair."""

    # Empty grid to fill: one row per test image, one column per training image
    dists = np.zeros((test.shape[0], train.shape[0]), dtype=np.float32)

    # For each test image
    for i in range(test.shape[0]):
        # For each training image
        for j in range(train.shape[0]):
            # get difference between each pixel
            diff = test[i] - train[j]

            # Square, sum, and square-root to get their distance; store it at row i, column j
            dists[i, j] = np.sqrt(np.sum(diff ** 2))
    return dists

def one_loop(test: np.ndarray, train: np.ndarray) -> np.ndarray:

    # Empty grid to fill: one row per test image, one column per training image
    dists = np.zeros((test.shape[0], train.shape[0]), dtype=np.float32)

    # For each test image
    for i in range(test.shape[0]):

        # Subtract test image i from every training image at once:
        diff = train - test[i]

        # Square, sum each row (axis=1), and square-root: one distance per
        # training image, shape (n_train,). Fill all of row i in one go.
        dists[i] = np.sqrt(np.sum(diff ** 2, axis = 1))
    return dists
    


def no_loops(test: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Compute distances all at once with |a-b|² = |a|² + |b|² - 2a·b."""

    # Squared length of each test image, as a column: (n_test, 1)
    test_sq = np.sum(test ** 2, axis=1)[:, None]
    print(test_sq)
    # Squared length of each training image, as a row: (1, n_train)
    train_sq = np.sum(train ** 2, axis=1)[None, :]
    print(train_sq)
    #[:, None] and [None, :] add a dimension of size 1. That turns a flat list of lengths into a column or a row, so that adding them broadcasts to the full grid, with each cell [i, j] getting test length i plus training length j.


    # Dot product of every test image with every training image: (n_test, n_train)
    cross = test @ train.T
    print(cross)

    # Column + row broadcasts to the full grid; rounding can leave tiny
    # negatives, so clip at zero before the square root
    sq_dists = test_sq + train_sq - 2 * cross
    print(sq_dists)
    print(np.sqrt(np.maximum(sq_dists, 0)))

if __name__ == "__main__":
    from knn_mnist.data import load_mnist

    X_train, y_train, X_test, y_test = load_mnist()

    #d1 = two_loops(X_test[:5], X_train[:1000])
    #d2 = one_loop(X_test[:5], X_train[:1000])
    d3 = no_loops(X_test[:5], X_train[:1000])
    #print(np.allclose(d1, d2)) 