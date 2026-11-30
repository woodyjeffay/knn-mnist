"""Choose k on a validation set, then score the chosen k once on the test set.

Run from the project's top folder:

    python -m knn_mnist.tune            # full run, about a minute
    python -m knn_mnist.tune --quick    # small run to check everything works

Picking k by its test-set score would make that score optimistic, because the
test set would have been used to choose. So the last 10,000 training images
are held back as a validation set: each k is scored on them, the best is
chosen, and only then is the test set used, once.

Writes results/k_sweep.csv and results/k_sweep.png, and prints a summary.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from knn_mnist.data import load_mnist
from knn_mnist.distances import no_loops
from knn_mnist.knn import accuracy

K_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20]
N_VALIDATION = 10_000
BATCH = 500
RESULTS_DIR = Path("results")


def nearest_labels(test, train, y_train, k_max):
    """Labels of each test image's k_max nearest training images, nearest first.

    Returns shape (n_test, k_max). Computing this once means every k up to
    k_max can be scored without recomputing any distances: the first k
    columns are the k nearest.
    """
    out = []
    for start in range(0, len(test), BATCH):
        dists = no_loops(test[start:start + BATCH], train)
        # argpartition finds the k_max smallest without sorting all 60,000...
        idx = np.argpartition(dists, k_max - 1, axis=1)[:, :k_max]
        # ...then only those k_max are sorted, nearest first.
        order = np.argsort(np.take_along_axis(dists, idx, axis=1), axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        out.append(y_train[idx])
    return np.concatenate(out)


def vote(labels):
    """Majority vote along each row of an (n, k) label array; ties go to the smaller digit.

    Same rule as knn.predict, done for every row at once: count how many
    times each digit 0–9 appears in each row, then take the most frequent.
    """
    counts = (labels[:, :, None] == np.arange(10)).sum(axis=1)   # (n, 10)
    return counts.argmax(axis=1)


def save_csv(rows, path):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "validation_accuracy"])
        writer.writerows(rows)


def plot(rows, best_k, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed, so no chart. Run: pip install -e ".[bench]"')
        return

    colour, text, grid = "#257de0", "#333333", "#e5e5e5"
    ks = [r[0] for r in rows]
    accs = [r[1] * 100 for r in rows]
    best_acc = dict(rows)[best_k] * 100

    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    ax.plot(ks, accs, color=colour, linewidth=2, marker="o", markersize=5)
    ax.annotate(f"best: k = {best_k}, {best_acc:.2f}%", (best_k, best_acc),
                xytext=(0, 12), textcoords="offset points", ha="center",
                fontsize=9, color=text)

    ax.set_xlabel("k (neighbours voting)", color=text)
    ax.set_ylabel("Validation accuracy (%)", color=text)
    ax.set_title("Validation accuracy by k", loc="left", color=text, fontsize=11)
    ax.set_xticks(ks)
    ax.grid(True, axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=text, labelsize=8)
    ax.margins(y=0.15)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true",
                        help="use small subsets, to check it runs")
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = load_mnist()
    n_val = N_VALIDATION
    if args.quick:
        X_train, y_train = X_train[:6000], y_train[:6000]
        X_test, y_test = X_test[:500], y_test[:500]
        n_val = 1000

    # Hold back the last n_val training images for choosing k.
    X_fit, y_fit = X_train[:-n_val], y_train[:-n_val]
    X_val, y_val = X_train[-n_val:], y_train[-n_val:]
    k_max = max(K_VALUES)

    print(f"Scoring each k on {len(X_val):,} validation images "
          f"(neighbours drawn from the other {len(X_fit):,})...")
    labels = nearest_labels(X_val, X_fit, y_fit, k_max)
    rows = []
    for k in K_VALUES:
        acc = accuracy(vote(labels[:, :k]), y_val)
        rows.append((k, acc))
        print(f"  k = {k:>2}   {acc:.4f}")

    # Highest accuracy wins; on a tie, the smaller k (simpler model).
    best_k = max(rows, key=lambda r: (r[1], -r[0]))[0]

    RESULTS_DIR.mkdir(exist_ok=True)
    save_csv(rows, RESULTS_DIR / "k_sweep.csv")
    plot(rows, best_k, RESULTS_DIR / "k_sweep.png")

    print(f"\nBest k on validation: {best_k}")
    print(f"Scoring k = {best_k} once on {len(X_test):,} test images "
          f"(neighbours drawn from all {len(X_train):,} training images)...")
    test_labels = nearest_labels(X_test, X_train, y_train, best_k)
    print(f"  test accuracy: {accuracy(vote(test_labels), y_test):.4f}")

    print(f"\nSaved {RESULTS_DIR / 'k_sweep.csv'} and {RESULTS_DIR / 'k_sweep.png'}")


if __name__ == "__main__":
    main()
