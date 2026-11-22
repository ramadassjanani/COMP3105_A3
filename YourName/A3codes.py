import numpy as np
import scipy as sp
from scipy.optimize import minimize
from scipy.special import logsumexp
import time


# Question 1: Linear Multi-Class Classifier
# (a): Implement 'W = minMulDev(X, Y)'
def minMulDev(X, Y):
    # Training a multi-class logistic regression model by determining the optimal
    # weights that minimize the average multinomial deviance for the given training data (X, Y).

    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    n, d = X.shape  # number of training points and number of features
    k = Y.shape[1]  # number of classes

    def objective(w):
        # J(W) = (1/n) * ∑_{n, i=1} [ log( (1_k)^⊤ * e^(W^⊤ * x_i) ) − (y_i)^⊤ * W^⊤ * x_i ]
        # J(W) = (1/n) * ∑_{n, i=1} [ log( (1_k)^⊤ * e^(Z) ) − (y_i)^⊤ * Z ]
        # J(W) = (1/n) * [ ∑_{n, i=1} log( (1_k)^⊤ * e^(Z) ) − ∑_{n, i=1} (y_i)^⊤ * Z ]
        # J(W) = (1/n) * [ ∑_{n, i=1} log( ∑_{k, j=1} e^(Z_j) ) − ∑_{n, i=1} (y_i)^⊤ * Z ]

        # Calculate the average multinomial deviance for 1D array of weights W.

        # The optimizer uses a 1D array; the model uses a d-by-k matrix.
        W = w.reshape(d, k)

        # Each row of Z contains one example's class scores.
        Z = X @ W

        # scipy.special.logsumexp function = ln(∑ e^(z_i))
        # Calculate ln(∑_{k, j=1} e^(Z_j)) for each example.
        ln_sum_exp = logsumexp(Z, axis=1)

        # Calculate y^T z for each example using its one-hot label.
        y_dot_z = np.sum(Y * Z, axis=1)

        # Average multinomial deviance over the n training examples.
        J = np.sum(ln_sum_exp - y_dot_z) / n

        return J

    # Initial weights, 1D array for the optimizer.
    w0 = np.zeros(d * k)

    result = minimize(
        fun=objective,
        x0=w0,
    )

    W = result.x.reshape(d, k)

    return W

# (b): Implement 'Yhat = classify(Xtest, W)'
def classify(Xtest, W):
    # Classify each example in Xtest using the learned weights W.
    # Return a one-hot class indicator/label for each input test example.

    Xtest = np.asarray(Xtest, dtype=float)
    W = np.asarray(W, dtype=float)

    n = Xtest.shape[0]  # Number of training points
    k = W.shape[1]      # Number of classes

    Z = Xtest @ W

    # For each example, find the index of the maximum score (the predicted class).
    Yhat = np.zeros((n, k))
    Yhat[np.arange(n), np.argmax(Z, axis=1)] = 1
        # Example when n = 3, k = 3:
        #     Yhat[   row,       column] = 1 ->
        #     Yhat[[0, 1, 2], [2, 0, 1]] = 1 -> 
        #     Yhat = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]

    return Yhat

# (c): Implement 'acc = calculateAcc(Yhat, Y)'
def calculateAcc(Yhat, Y):
    # Calculate the classification accuracy of the prediction and label matrix Yhat and Y.
    # Return a scalar accuracy of the prediction as a float between 0 and 1.

    Yhat = np.asarray(Yhat, dtype=float)
    Y = np.asarray(Y, dtype=float)

    n = Y.shape[0]  # Number of training points

    # Count the number of correct predictions.
    correct_predictions = np.sum(np.argmax(Yhat, axis=1) == np.argmax(Y, axis=1))
        # Example when Yhat = [[0, 0, 1], [1, 0, 0], [0, 1, 0]] and 
        #                 Y = [[0, 0, 1], [1, 0, 0], [1, 0, 0]]:

        # np.sum( np.asarray([2, 0, 1]) == np.asarray([2, 0, 0]) ) = 2
        # (2 == 2) + (0 == 0) + (1 == 0) = 2 out of 3 predictions are correct.

    # Calculate accuracy as the ratio of correct predictions to total examples.
    acc = correct_predictions / n

    return acc

# Q2:

# (a)

#X is the input matrix of size n x d
#k is the dimensions to consider with 1 <= k <= d
# Return:
# U of projecting directions size k x d
# mu of training mean size d x 1
def PCA(X, k):
    n, d = X.shape
    X = X.astype(float)
    mean = np.mean(X, axis = 0).reshape(d, 1)
    X = X - mean.T

    XTX = X.T @ X

    evals, evectors = sp.linalg.eigh(XTX, subset_by_index=[d-k,d-1], driver="evr")

    return evectors.T, mean

# (b)

#Xtest is the input matrix of size m x d
#mu is the training mean of size d x 1
#U is the projection matrix of size k x d
#Return: projected features of Xtest onto U of size m x k
def projPCA(Xtest, mu, U):
    return (Xtest - mu.T) @ U.T

# (c)

# X is the input matrix of size n x d
# k is the deimensions to consider with 1 <= k <= n - 1
# kernel_func is the kernel function to use with PCA
#Return: A is the matrix of size k x n
def kernelPCA(X, k, kernel_func):
    X = X.astype(float)
    n, d = X.shape
    K = kernel_func(X,X)
    #otherK = K - ((1/n) * np.ones([n,n]) @ K) - ((1/n) * K @ np.ones([n,n])) + ((1/(n ** 2)) * np.ones([n,n]) @ K @ np.ones([n,n]))
    centered_K = K - np.mean(K, axis = 0) - np.mean(K, axis = 1).reshape(n,1) + np.mean(K)

    evals, evectors = sp.linalg.eigh(centered_K, subset_by_index=[n-k,n-1], driver="evr")

    sqrtEVals = np.sqrt(evals)
    evectors = evectors / sqrtEVals
    
    return evectors.T


#Q3

# (a)

def kmeans(X, k, max_iter=1000):
    pass

# (b)

def repeatKmeans(X, k, n_runs=100):
    pass

# (c)

def chooseK(X, k_candidates=[2,3,4,5,6,7,8,9]):
    pass

# (d)

def kernelKMeans(X, kernel_func, k, init_Y, max_iter=1000):
    pass