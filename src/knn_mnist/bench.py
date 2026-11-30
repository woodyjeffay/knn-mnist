"""Time the three distance functions against each other, and plot the results.

Run from the project's top folder:

    python -m knn_mnist.bench            # full run, about 5–10 minutes
    python -m knn_mnist.bench --quick    # small run to check everything works

Writes results/timings.csv and results/timings.png, and prints a summary.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from knn_mnist.data import load_mnist
from knn_mnist.distances import no_loops, one_loop, two_loops
from knn_mnist.knn import accuracy, predict

VERSIONS = {"two loops": two_loops, "one loop": one_loop, "no loops": no_loops}

# How many test images each version is timed on. The loop versions stop early
# because they are slow: two loops on all 10,000 would take about half an hour.
SIZES = {
    "two loops": [10, 25, 50, 100, 200],
    "one loop": [10, 25, 50, 100, 200, 500, 1000],
    "no loops": [10, 25, 50, 100, 200, 500, 1000, 2000, 5000, 10000],
}
QUICK_SIZES = {
    "two loops": [5, 10, 20],
    "one loop": [5, 10, 20, 50],
    "no loops": [5, 10, 20, 50, 100, 200],
}

# Test images are processed this many at a time, so the distance grid never
# holds more than BATCH × 60,000 numbers (about 120 MB) at once.
BATCH = 500

RESULTS_DIR = Path("results")


def run_in_batches(distance, test, train):
    """Compute all distances, a batch of test images at a time, and discard them."""
    for start in range(0, len(test), BATCH):
        distance(test[start:start + BATCH], train)


def time_once(distance, test, train) -> float:
    start = time.perf_counter()
    run_in_batches(distance, test, train)
    return time.perf_counter() - start


def time_version(distance, test, train) -> float:
    """Seconds taken. Fast runs are repeated and the best kept, to cut noise."""
    seconds = time_once(distance, test, train)
    if seconds < 1.0:
        seconds = min([seconds] + [time_once(distance, test, train) for _ in range(2)])
    return seconds


def check_versions_agree(test, train):
    """Refuse to time anything unless all three versions give the same answers."""
    expected = two_loops(test[:10], train[:500])
    assert np.allclose(one_loop(test[:10], train[:500]), expected, rtol=1e-5)
    assert np.allclose(no_loops(test[:10], train[:500]), expected, rtol=1e-4)


def classify_all(test, train, y_train, k):
    """Predict every test image with the no-loop version, in batches."""
    predictions = []
    for start in range(0, len(test), BATCH):
        dists = no_loops(test[start:start + BATCH], train)
        predictions.append(predict(dists, y_train, k=k))
    return np.concatenate(predictions)


def save_csv(rows, path):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["version", "n_test", "n_train", "seconds"])
        writer.writerows(rows)


def plot(rows, n_train, path):
    """Log–log chart of time against number of test images, one line per version."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed, so no chart. Run: pip install -e ".[bench]"')
        return

    colours = {"two loops": "#257de0", "one loop": "#f47230", "no loops": "#00b894"}
    text, grid = "#333333", "#e5e5e5"

    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    for name, colour in colours.items():
        xs = [r[1] for r in rows if r[0] == name]
        ys = [r[3] for r in rows if r[0] == name]
        ax.plot(xs, ys, color=colour, linewidth=2, marker="o", markersize=5, label=name)
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=text)

    ax.set_xscale("log")
    ax.set_yscale("log")
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,g}")
    ax.xaxis.set_major_formatter(plain)
    ax.yaxis.set_major_formatter(plain)
    ax.set_xlabel("Test images classified", color=text)
    ax.set_ylabel("Seconds (log scale)", color=text)
    ax.set_title(f"Time to compute distances to {n_train:,} training images",
                 loc="left", color=text, fontsize=11)
    ax.grid(True, which="major", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=text, labelsize=8)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.margins(x=0.15)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true",
                        help="use 5,000 training images and small sizes, to check it runs")
    parser.add_argument("--k", type=int, default=3, help="neighbours for the accuracy check")
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = load_mnist()
    if args.quick:
        X_train, y_train = X_train[:5000], y_train[:5000]
        X_test, y_test = X_test[:500], y_test[:500]
    sizes = QUICK_SIZES if args.quick else SIZES
    n_train = len(X_train)

    print("Checking the three versions agree...")
    check_versions_agree(X_test, X_train)

    rows = []
    for name, distance in VERSIONS.items():
        for n in sizes[name]:
            seconds = time_version(distance, X_test[:n], X_train)
            rows.append((name, n, n_train, seconds))
            print(f"  {name:<10} {n:>6,} test images  {seconds:9.3f} s")

    RESULTS_DIR.mkdir(exist_ok=True)
    save_csv(rows, RESULTS_DIR / "timings.csv")
    plot(rows, n_train, RESULTS_DIR / "timings.png")

    # Speed-ups at the largest size all three versions were timed on.
    common = max(set.intersection(*(set(sizes[name]) for name in VERSIONS)))
    at = {r[0]: r[3] for r in rows if r[1] == common}
    print(f"\nAt {common} test images:")
    print(f"  one loop is {at['two loops'] / at['one loop']:.0f}× faster than two loops")
    print(f"  no loops is {at['two loops'] / at['no loops']:.0f}× faster than two loops")

    print(f"\nClassifying {len(X_test):,} test images with k = {args.k}...")
    preds = classify_all(X_test, X_train, y_train, args.k)
    print(f"  accuracy: {accuracy(preds, y_test):.4f}")

    print(f"\nSaved {RESULTS_DIR / 'timings.csv'} and {RESULTS_DIR / 'timings.png'}")


if __name__ == "__main__":
    main()
