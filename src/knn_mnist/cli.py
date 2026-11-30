"""Classify the MNIST test set with kNN and print the results.

    knn-mnist                  # all 10,000 test images, k = 3
    knn-mnist --k 5            # a different k
    knn-mnist --n-test 1000    # fewer test images, for a quicker run

Run from the project's top folder, so data/ can be found.
"""

import argparse
import time

import numpy as np

from knn_mnist.data import load_mnist
from knn_mnist.knn import accuracy, classify


def main():
    parser = argparse.ArgumentParser(description="k-nearest neighbours on MNIST")
    parser.add_argument("--k", type=int, default=3, help="neighbours that vote (default 3)")
    parser.add_argument("--n-test", type=int, default=10_000,
                        help="how many test images to classify (default all 10,000)")
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = load_mnist()
    X_test, y_test = X_test[:args.n_test], y_test[:args.n_test]
    print(f"Loaded {len(X_train):,} training and {len(X_test):,} test images")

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
