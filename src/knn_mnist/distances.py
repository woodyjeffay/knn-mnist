"""Three ways to compute the distance from every test image to every training image."""

import numpy as np

def two_loops(test: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Loop over every (test, train) pair."""

    
    dists = np.zeros((test.shape[0], train.shape[0]), dtype=np.float32)

    for i in range(test.shape[0]):
        for j in range(train.shape[0]):
            diff = test[i] - train[j]

            dists[i, j] = np.sqrt(np.sum(diff ** 2))
    return dists

def one_loop(test: np.ndarray, train: np.ndarray) -> np.ndarray:

    dists = np.zeros((test.shape[0], train.shape[0]), dtype=np.float32)

    for i in range(test.shape[0]):
        diff = train - test[i]
        dists [i] = np.sqrt(np.sum(diff ** 2, axis = 1))
    return dists
    


def vectorised():
    pass


if __name__ == "__main__":
    from knn_mnist.data import load_mnist

    X_train, y_train, X_test, y_test = load_mnist()

    d1 = two_loops(X_test[:5], X_train[:1000])
    d2 = one_loop(X_test[:5], X_train[:1000])
    print(np.allclose(d1, d2)) 