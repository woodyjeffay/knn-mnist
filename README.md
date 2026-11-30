# kNN on MNIST in pure NumPy

A k-nearest-neighbours classifier for handwritten digits, written three ways: with two nested loops, with one loop, and with no loops. The three give the same answers; the point of the project is how much faster each version is, and why.

## The data

[MNIST](https://en.wikipedia.org/wiki/MNIST_database) is 70,000 handwritten digits, 0 to 9: 60,000 training images and 10,000 test images. Each image is 28 × 28 greyscale pixels, so 784 numbers between 0 and 255, labelled with the digit it shows.

The data isn’t included in this repo. Download the four IDX files, unzip them, and put them in `data/`:

```
data/
├── train-images.idx3-ubyte
├── train-labels.idx1-ubyte
├── t10k-images.idx3-ubyte
└── t10k-labels.idx1-ubyte
```

`data.py` parses them directly with `np.frombuffer`; no machine-learning library is needed.

## How kNN works

kNN doesn’t learn anything in advance. To classify a new image it:

1. Measures the distance from the image to every training image. Treating each image as a point in 784-dimensional space, this is the Euclidean distance: subtract pixel by pixel, square, sum, and take the square root.
2. Finds the *k* closest training images.
3. Takes a vote on their labels. If two of the three nearest are 7s, it predicts 7.

Almost all the work is in step 1: 10,000 test images × 60,000 training images is 600 million distances, each over 784 pixels.

## Three ways to compute the distances

All three are in `src/knn_mnist/distances.py` and return the same `(n_test, n_train)` grid of distances.

- **Two loops** compute one distance per step: for each test image, for each training image.
- **One loop** compares one test image with all 60,000 training images at once. NumPy broadcasting subtracts the test image from every training row in a single operation.
- **No loops** never compute a difference at all. It expands the distance as ‖a − b‖² = ‖a‖² + ‖b‖² − 2a·b, which turns the whole grid into one matrix multiplication plus two cheap sums.

## Results

### Speed

![Time to compute distances, by version](figures/timings.png)

Distances from test images to all 60,000 training images, on a MacBook Air:

| Test images | Two loops | One loop | No loops |
|---:|---:|---:|---:|
| 10 | 1.27 s | 0.22 s | 0.026 s |
| 100 | 12.0 s | 2.19 s | 0.035 s |
| 200 | 24.6 s | 4.81 s | 0.049 s |
| 1,000 | — | 23.3 s | 0.17 s |
| 10,000 | — | — | 2.30 s |

At 200 test images, one loop is 5× faster than two loops, and no loops is about 500× faster. Two loops would take roughly 20 minutes for the full test set; no loops takes about 2 seconds.

The no-loop line is nearly flat at small sizes: there, the fixed cost of each call outweighs the arithmetic.

### Accuracy

With k = 3, the classifier gets **97.05%** of the 10,000 test images right.

![Validation accuracy by k](figures/k_sweep.png)

To choose k, `tune.py` holds back the last 10,000 training images as a validation set, scores each k on them, and only then scores the chosen k once on the test set. Choosing k by its test score would make that score optimistic, since the test set would have been used to make the choice.

Validation accuracy peaks at k = 4 (97.26%), with k = 1 to 6 all within 0.2 percentage points of each other, and falls off as k grows. On the test set, k = 4 scores 96.82%.

## Running it

Set up a virtual environment and install the package with its test and benchmark extras:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,bench]"
```

| Command | What it does | Time |
|---|---|---|
| `knn-mnist` | Classify the test set and print accuracy, by digit too. Takes `--k` and `--n-test`. | ~10 s |
| `python -m knn_mnist.bench` | Time the three distance versions; writes `results/timings.csv` and `results/timings.png` | a few minutes |
| `python -m knn_mnist.tune` | Choose k on a validation set, then score it on the test set; writes `results/k_sweep.csv` and `results/k_sweep.png` | about a minute |
| `pytest` | Run the tests | < 1 s |

`bench` and `tune` also take `--quick`, which runs on small subsets in seconds.

## Tests

The tests never touch the real data: they build tiny inputs by hand, so they run offline in under a second.

- **`test_data.py`**: the IDX parser on hand-built image and label files; rejects a wrong magic number and a truncated file; checks that images load as `float32`, since in `uint8` 3 − 5 wraps round to 254 and would corrupt every distance.
- **`test_distances.py`**: all three versions on a 3-4-5 triangle, output shape, zero distance from an image to itself (with no `nan` from rounding), and agreement on random images.
- **`test_knn.py`**: k = 1, majority voting, ties going to the smaller digit, the accuracy calculation, and that classifying in batches gives the same answers as one big grid.
- **`test_tune.py`**: the k-sweep’s neighbour ordering and voting, and that it matches `predict` for every k from 1 to 9.

## Layout

```
src/knn_mnist/
├── data.py        # parse the IDX files into NumPy arrays
├── distances.py   # two_loops, one_loop, no_loops
├── knn.py         # predict, classify (in batches), and accuracy
├── cli.py         # the knn-mnist command
├── bench.py       # timing benchmark
└── tune.py        # choosing k
tests/
figures/           # charts used in this README
```
