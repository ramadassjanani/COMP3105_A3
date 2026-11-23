import numpy as np
import scipy as sp
from scipy.optimize import minimize
from scipy.special import logsumexp
from A3helpers import generateData, augmentX, plotPoints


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

#--------------------------------------------------------- Q2 ---------------------------------------------------------

# (a)

# Question 2: Principal Component Analysis
# (a): Implement 'U, mu = PCA(X, k)'
#X is the input matrix of size n x d
#k is the dimensions to consider with 1 <= k <= d
# Return:
# U of projecting directions size k x d
# mu of training mean size d x 1
def PCA(X, k):
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    mu = np.mean(X, axis = 0).reshape(d, 1)
    X = X - mu.T

    XTX = X.T @ X

    evals, evectors = sp.linalg.eigh(XTX, subset_by_index=[d-k,d-1], driver="evr")
    U = evectors.T

    return U, mu

# (b): Implement 'Xproj = projPCA(Xtest, mu, U)'
#Xtest is the input matrix of size m x d
#mu is the training mean of size d x 1
#U is the projection matrix of size k x d
#Return: projected features of Xtest onto U of size m x k
def projPCA(Xtest, mu, U):
    Xtest = np.asarray(Xtest, dtype=float)
    Xproj = (Xtest - mu.T) @ U.T
    return Xproj

# (c): Implement 'A = kernelPCA(X, k, kernel_func)'
# X is the input matrix of size n x d
# k is the deimensions to consider with 1 <= k <= n - 1
# kernel_func is the kernel function to use with PCA
#Return: A is the matrix of size k x n
def kernelPCA(X, k, kernel_func):
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    K = np.asarray(kernel_func(X, X), dtype=float)
    #otherK = K - ((1/n) * np.ones([n,n]) @ K) - ((1/n) * K @ np.ones([n,n])) + ((1/(n ** 2)) * np.ones([n,n]) @ K @ np.ones([n,n]))
    centered_K = K - np.mean(K, axis = 0) - np.mean(K, axis = 1).reshape(n,1) + np.mean(K)

    evals, evectors = sp.linalg.eigh(centered_K, subset_by_index=[n-k,n-1], driver="evr")

    sqrtEVals = np.sqrt(evals)
    evectors = evectors / sqrtEVals
    
    return evectors.T

# (d): Implement 'Xproj = projKernelPCA(Xtest, Xtrain, kernel_func, A)'
def projKernelPCA(Xtest, Xtrain, kernel_func, A):

    Xtest = np.asarray(Xtest, dtype=float)
    Xtrain = np.asarray(Xtrain, dtype=float)

    # Test-to-training kernel matrix: m-by-n.
    K_te_tr = kernel_func(Xtest, Xtrain)

    # Training-to-training kernel matrix: n-by-n.
    K_tr_tr = kernel_func(Xtrain, Xtrain)

    # Training kernel column means: 1-by-n.
    mean_tr_columns = np.mean(K_tr_tr, axis=0, keepdims=True)

    # Each test point's average kernel value against training points: m-by-1.
    mean_te_rows = np.mean(K_te_tr, axis=1, keepdims=True)

    # Overall training kernel mean: scalar.
    mean_tr_all = np.mean(K_tr_tr)

    # Center relative to the training mean in feature space.
    K_tilde_te_tr = (
        K_te_tr
        - mean_tr_columns
        - mean_te_rows
        + mean_tr_all
    )

    # Project onto the directions represented by A: m-by-k.
    Xproj = K_tilde_te_tr @ A.T

    return Xproj

# (e): Implement 'train_acc, test_acc = synClsExperimentsPCA()'
def synClsExperimentsPCA():
    n_runs = 100
    n_train = 128
    n_test = 1000
    dim_list = [1, 2]
    gen_model_list = [1, 2]
    train_acc = np.zeros([len(dim_list), len(gen_model_list), n_runs])
    test_acc = np.zeros([len(dim_list), len(gen_model_list), n_runs])
    
    np.random.seed(50)
    
    for r in range(n_runs):
        for i, k in enumerate(dim_list):
            for j, gen_model in enumerate(gen_model_list):
                Xtrain, Ytrain = generateData(n=n_train, gen_model=gen_model)
                Xtest, Ytest = generateData(n=n_test, gen_model=gen_model)
                
                U, mu = PCA(Xtrain, k)

                #Call your projPCA to find the new features
                Xtrain_proj = projPCA(Xtrain, mu, U)
                Xtest_proj = projPCA(Xtest, mu, U)
                
                Xtrain_proj = augmentX(Xtrain_proj) # add augmentation
                Xtest_proj = augmentX(Xtest_proj)
                
                W = minMulDev(Xtrain_proj, Ytrain) # from Q1
                Yhat = classify(Xtrain_proj, W) # from Q1
                train_acc[i, j, r] = calculateAcc(Yhat, Ytrain) # from Q1
                
                Yhat = classify(Xtest_proj, W)
                test_acc[i, j, r] = calculateAcc(Yhat, Ytest)
    
    #Compute the average accuracies over runs
    train_acc = np.mean(train_acc, axis=2)
    test_acc = np.mean(test_acc, axis=2)

    #Return 2-by-2 train accuracy and 2-by-2 test accuracy
    return train_acc, test_acc

#--------------------------------------------------------- Q3 ---------------------------------------------------------

#Question 3: k-means
# (a): Implement 'Y, U, obj_val = kmeans(X, k, max_iter=1000)'
# X is a input matrix of size n x d
# k is a scalar integer of clusters thats 1 < k < n
# max_iter is a scalar integer on the max iterations of the algorihtm
# Returns:
# Y is a membership/assignment matrix of size n x k
# U is a matrix of cluster centers of size k x d
# obj_val is the scalar objective vlaue achieved
def kmeans(X, k, max_iter=1000):
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    assert max_iter > 0 and 1 < k < n
    U = X[np.random.default_rng().choice(range(0,n), size = k, replace=False)]
    for i in range(max_iter):
        D = sp.spatial.distance.cdist(X, U, 'sqeuclidean')
        Y = np.zeros(D.shape)
        Y[range(D.shape[0]), np.argmin(D, axis=1)] = 1
        #Y = np.where(D == np.min(D, axis = 1).reshape(n, 1), 1, 0)
        old_U = U
        U = np.linalg.pinv(Y) @ X
        if np.allclose(old_U, U):
            break
    obj_val = (0.5 / n) * np.sum(D.min(axis=1))
    return Y, U, obj_val

# (b): Implement 'Y, U, obj_val = repeatKmeans(X, k, n_runs=100)'
# X is an input matrix of size n x d
# k is the scalar amount of clusters thats 1 < k < n
# n_runs is the scalar amount of runs to do
# Returns
# Y is a membership/assignment matrix of size n x k
# U is a matrix of cluster centers of size k x d
# obj_val is the scalar objective value that corresponds to the best sol and obj_val of the runs
def repeatKmeans(X, k, n_runs=100):
    best_obj_val = float('inf')
    bestY = None
    bestU = None
    for r in range(n_runs):
        Y, U, obj_val = kmeans(X, k)
        if obj_val < best_obj_val:
            best_obj_val = obj_val
            bestY = Y
            bestU = U
    return bestY, bestU, best_obj_val

# (c): Implement 'obj_val_list = chooseK(X, k_candidates=[2,3,4,5,6,7,8,9])'
# X is an input matrix of size n x d
# k_candidates is a list of candidate k values to test
# Returns: obj_val_list is a list of obj_val for each k value in the candidate list
def chooseK(X, k_candidates=[2,3,4,5,6,7,8,9]):
    obj_val_list = []
    for k in k_candidates:
        Y, U, obj_val = repeatKmeans(X, k)
        obj_val_list.append(obj_val)
    return obj_val_list

# (d): Implement 'Y, obj_val = kernelKmeans(X, kernel_func, k, init_Y, max_iter=1000)'
# X is an input matrix of size n x d
# kernel_func is a callable kernel function
# k is the scalar amount of clusters thats 1 < k < n
# init_Y is the initial assignment matrix of size n x k
# max_iter is the scalar maximum iterations of the algorithm to run
# Returns:
# Y is a membership/assignment matrix of size n x k
# obj_val is the scalar objective value obtained with the solution
def kernelKmeans(X, kernel_func, k, init_Y, max_iter=1000):
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    assert max_iter > 0 and 1 < k < n
    K = kernel_func(X, X)
    Y = init_Y
    for i in range(max_iter):
        Y_plus = np.linalg.pinv(Y)
        D = np.diag(K).reshape(n, 1) @ np.ones([1,k]) + np.ones([n,1]) @ np.diag(Y_plus @ K @ Y_plus.T).reshape(1, k) - (2 * K @ Y_plus.T)
        old_Y = Y
        Y = np.zeros(D.shape)
        Y[range(D.shape[0]), np.argmin(D, axis=1)] = 1
        #Y = np.where(D == np.min(D, axis = 1).reshape(n, 1), 1, 0)
        if np.allclose(old_Y, Y):
            break
    obj_val = (0.5 / n) * np.sum(D.min(axis=1))
    return Y, obj_val