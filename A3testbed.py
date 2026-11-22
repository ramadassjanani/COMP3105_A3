# COMP 3105 Assignment 3
# Carleton University
# NOTE: This is a sample script to show you how your functions will be called. 
#       You can use this script to visualize your models once you finish your codes. 
#       This script is not meant to be thorough (it does not call all your functions).
#       We will use a different script to test your codes. 

import numpy as np
from matplotlib import pyplot as plt

import YourName.A3codes as A3codes
from A3helpers import augmentX, gaussKernel, plotModel, generateData, plotPoints

from A3helpers import synClsExperiments
from YourName.A3codes import minMulDev, classify, calculateAcc


def _plotCls():
    n = 100

    # Reproduce the same randomly generated dataset for this debug check.
    np.random.seed(0)

    # Generate data.
    Xtrain, Ytrain = generateData(n=n, gen_model=1)		# Train accuracy: 0.87
	# Xtrain, Ytrain = generateData(n=n, gen_model=2)		# Train accuracy: 0.94
    Xtrain = augmentX(Xtrain)

    # Learn the weights.
    W = A3codes.minMulDev(Xtrain, Ytrain)

    # Predict training labels and calculate accuracy.
    Yhat = A3codes.classify(Xtrain, W)
    acc = A3codes.calculateAcc(Yhat, Ytrain)

    print(f"Train accuracy: {acc}")

    plotModel(Xtrain, Ytrain, W, A3codes.classify)

# Print the Accuracy tables needed to analyzefor Q1_d
def printAccuracyTable(title, acc):
    """Display a 4-by-2 accuracy matrix as a percentage table."""

    n_train_list = [16, 32, 64, 128]

    print(f"\n{title}")
    print(f"{'n':>6} {'Model 1':>12} {'Model 2':>12}")
    print("-" * 32)

    for i, n_train in enumerate(n_train_list):
        model_1_acc = acc[i, 0]
        model_2_acc = acc[i, 1]

        print(
            f"{n_train:>6} "
            f"{model_1_acc:>11.2%} "
            f"{model_2_acc:>11.2%}"
        )


def _testPCA():
	train_acc, test_acc = A3codes.synClsExperimentsPCA()
	print("Train accuracy: \n", train_acc)
	print("Test accuracy: \n", test_acc)
	return


def _plotKmeans():

	n = 100
	k = 3

	Xtrain, _ = generateData(n, gen_model=2)

	Y, U, obj_val = A3codes.kmeans(Xtrain, k)
	plotPoints(Xtrain, Y)
	plt.legend()
	plt.show()

	return


def _plotKernelKmeans():
	Xtrain, _ = generateData(n=100, gen_model=3)
	kernel_func = lambda X1, X2: gaussKernel(X1, X2, 0.25)
	n, d = Xtrain.shape
	k = 2
	init_Y = np.zeros([n, k])
	init_Y[range(n), np.random.default_rng().integers(low = 0, high = k, size = n)] = 1

	Y, obj_val = A3codes.kernelKmeans(Xtrain, kernel_func, k, init_Y)
	plotPoints(Xtrain, Y)
	plt.legend()
	plt.show()
	return


if __name__ == "__main__":

	# Debug for Q1_c
	# _plotCls()

	# Debug for Q1_d
	# Reset the random sequence before generating any experiment data.
	np.random.seed(0)
	
	train_acc, test_acc = synClsExperiments(
        minMulDev,
        classify,
        calculateAcc,
    )

	printAccuracyTable(
        "Table 1: Training accuracies with different number of training dataset sizes",
        train_acc,
    )

	printAccuracyTable(
        "Table 2: Test accuracies with different number of training dataset sizes",
        test_acc,
    )

	# _testPCA()
	# _plotKmeans()
	# _plotKernelKmeans()
