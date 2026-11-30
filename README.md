**MNIST** is a dataset of 70,000 handwritten digits, 0 to 9, collected in the 1990s from US Census Bureau staff and high-school students. Each image is 28 × 28 pixels in greyscale, so it’s 784 numbers between 0 (white) and 255 (black), and each comes labelled with the digit it shows. It’s split into 60,000 training images and 10,000 test images. It’s the standard first dataset in machine learning because it’s small, clean, and easy to picture, and plenty of methods do well on it.

**k-nearest neighbours (kNN)** KNN is a type of instance-based learning, or lazy learning, where the function is only approximated locally and all computation is deferred until classification. The KNN algorithm is among the simplest of all machine learning algorithms. (https://medium.com/analytics-vidhya/a-beginners-guide-to-knn-and-mnist-handwritten-digits-recognition-using-knn-from-scratch-df6fb982748a)

It is a non-parametric algorithm wherein it doesn’t require training data for inference, hence training is much faster while inference is much slower when compared to parametric learning algorithm for all obvious reasons.

1. Measures the distance from the new image to every training image. If you treat each image as a point in 784-dimensional space, the usual measure is Euclidean distance: subtract pixel by pixel, square, sum, and take the square root.
2. Finds the *k* closest training images, say k = 3.
3. Takes a vote on their labels. If two of the three nearest are 7s, it predicts 7.

The idea is that two images of the same digit have similar pixels, so they sit close together. On MNIST this simple method gets about 97% of test images right.

That’s also why it suits a loops-versus-vectorised exercise. Almost all the work is in step 1: millions of subtractions repeated across thousands of image pairs. Written as Python loops it crawls, and written as a few NumPy array operations it’s many times faster. So the week is less about the classifier itself and more about learning to think in arrays.

Does that change how you see the week? My earlier question still stands. Would you rather the main output be the working classifier and its accuracy, or the side-by-side timing of the loop and vectorised versions? I’d still lean towards the timing.

### Pseudocode for KNN

Anyone can implement a KNN model by following given below steps of pseudocode.

1. Load the data
2. Initialize the value of k
3. To getting the predicted class, iterate from 1 to the total number of training data points
4. Calculate the distance between test data and each row of training data. Here we will use Euclidean distance as our distance metric since it’s the most popular method. The other metrics that can be used are Chebyshev, cosine, etc.
5. Sort the calculated distances in ascending order based on distance values
6. Get top k rows from the sorted array
7. Get the most frequent class of these rows
8. Return the predicted class