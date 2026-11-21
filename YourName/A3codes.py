import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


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
        # Ex: Yhat[row, column] = 1 ->
        #     Yhat[[0, 1, 2], [2, 0, 1]] = 1 -> 
        #     Yhat = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]

    return Yhat