import YourName.A3codes as code
import numpy as np
import A3helpers as helper
import A3testbed as tester
from matplotlib import pyplot as plt

def testKernelKmeans():
    Xtrain, _ = helper.generateData(n=100, gen_model=3)
    kernel_func = lambda X1, X2: helper.gaussKernel(X1, X2, 0.25)

    Y, obj_val = code.repeatKernelKmeans(Xtrain, kernel_func, 2)
    tester.plotPoints(Xtrain, Y)
    plt.legend()
    plt.show()
    return

A = np.array([1, 2, 3])
B = np.array([1, 2, 3]).reshape(3, 1)
C = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

print(np.where(C == np.min(C, axis=1), 1, 0))

print(np.mean(C, axis = 0), np.mean(C, axis = 1), np.mean(C))

print(C - A)

print(C - B)

print(C - A - B + 1)


X = np.loadtxt("A3train.csv", delimiter=",")

print(X.shape)

U, mu = code.PCA(X, 20)

#helper.plotImgs(U)

A = code.kernelPCA(X, 20, helper.linearKernel)

print(U == A @ (X - mu.T))

print(np.allclose(U, A @ (X - mu.T), atol=0))

print(np.isclose(U, A @ (X - mu.T), atol=0))

print(U)

print(A @ (X - mu.T))

#helper.plotImgs(A @ (X - mu.T))

tester._plotKmeans()

tester._plotKernelKmeans()

testKernelKmeans()

Xtrain, Ytrain = helper.generateData(n=100, gen_model=2)
obj_val_list = code.chooseK(Xtrain)
diff = []

print(obj_val_list)
for x in range(1, len(obj_val_list)):
    diff.append(obj_val_list[x - 1] - obj_val_list[x])
print(diff)

#print(tester._testPCA())

#print(code.synClsExperimentsPCA())

'''
def repeatKernelKmeans(X, kernel_func, k, n_runs=10000):
    best_obj_val = float('inf')
    bestY = None
    for r in range(n_runs):
        n, d = X.shape
        init_Y = np.zeros([n, k])
        init_Y[range(n), np.random.default_rng().integers(low = 0, high = k, size = n)] = 1
        Y, obj_val = kernelKmeans(X, kernel_func, k, init_Y)
        if obj_val < best_obj_val:
            best_obj_val = obj_val
            bestY = Y
    return bestY, best_obj_val
'''