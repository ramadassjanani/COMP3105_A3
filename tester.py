import YourName.A3codes as code
import numpy as np
import A3helpers as helper
import A3testbed as tester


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

C[[0,1,2],[0, 1, 2]] = 1
print(C)