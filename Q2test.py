"""Tests for COMP 3105 Assignment 3, Question 2."""

import argparse
import traceback

import numpy as np
from numpy.testing import assert_allclose

import YourName.A3codes as A3codes
from A3helpers import linearKernel, gaussKernel


ATOL = 1e-7
RTOL = 1e-6


def makeData():
    """Create reproducible, nonzero-mean training and test data."""

    rng = np.random.default_rng(50)

    # Different feature spreads make the principal directions distinct.
    Xtrain = rng.normal(size=(24, 3)) * [4.0, 2.0, 0.5]
    Xtrain += [10.0, -5.0, 3.0]

    Xtest = rng.normal(size=(7, 3)) * [4.0, 2.0, 0.5]
    Xtest += [12.0, -2.0, 1.0]

    return Xtrain, Xtest


def centerTrainingKernel(K):
    """Reference centering using the explicit centering matrix H."""

    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n

    return H @ K @ H


def centerTestKernel(K_te_tr, K_tr_tr):
    """Reference test-kernel centering using the assignment's formula."""

    m, n = K_te_tr.shape

    ones_mn = np.ones((m, n))
    ones_nn = np.ones((n, n))

    K_tilde_te_tr = (
        K_te_tr
        - (ones_mn @ K_tr_tr) / n
        - (K_te_tr @ ones_nn) / n
        + (ones_mn @ K_tr_tr @ ones_nn) / (n * n)
    )

    return K_tilde_te_tr


def testPCA():
    """Q2(a): Check the mean, directions, and principal subspace."""

    Xtrain, _ = makeData()
    n, d = Xtrain.shape
    k = 2

    print("  1. Learn U and mu.")
    U, mu = A3codes.PCA(Xtrain, k)

    assert U.shape == (k, d), "U must have shape (k, d)."
    assert mu.shape == (d, 1), "mu must have shape (d, 1)."
    assert np.all(np.isfinite(U)), "U contains NaN or infinity."

    print("  2. Check the training mean and orthonormal directions.")
    expected_mu = np.mean(Xtrain, axis=0).reshape(d, 1)

    assert_allclose(mu, expected_mu, atol=ATOL, rtol=RTOL)
    assert_allclose(U @ U.T, np.eye(k), atol=ATOL, rtol=RTOL)

    print("  3. Compare the selected subspace with a reference solution.")
    X_tilde = Xtrain - expected_mu.T
    XTX = X_tilde.T @ X_tilde

    eigenvalues, eigenvectors = np.linalg.eigh(XTX)
    U_reference = eigenvectors[:, -k:].T

    # Subspace comparison avoids false failures from sign or row order.
    assert_allclose(
        U.T @ U,
        U_reference.T @ U_reference,
        atol=ATOL,
        rtol=RTOL,
    )

    # Every returned row must also be an eigenvector.
    captured_values = np.diag(U @ XTX @ U.T)

    assert_allclose(
        XTX @ U.T,
        U.T * captured_values,
        atol=ATOL,
        rtol=RTOL,
    )

    print("  4. Check one-example and one-feature inputs.")
    U_single, mu_single = A3codes.PCA(np.array([[2, 4, 6]]), 3)

    assert U_single.shape == (3, 3)
    assert_allclose(mu_single, [[2], [4], [6]])
    assert_allclose(U_single @ U_single.T, np.eye(3), atol=ATOL)

    U_one, mu_one = A3codes.PCA(np.array([[1], [3], [5]]), 1)

    assert U_one.shape == (1, 1)
    assert mu_one.shape == (1, 1)
    assert_allclose(mu_one, [[3.0]])


def testProjPCA():
    """Q2(b): Check projection using the supplied training mean."""

    Xtrain, Xtest = makeData()
    U, mu = A3codes.PCA(Xtrain, 2)

    print("  1. Compare projected coordinates with the formula.")
    Xproj = A3codes.projPCA(Xtest, mu, U)
    expected = (Xtest - mu.T) @ U.T

    assert Xproj.shape == (Xtest.shape[0], 2)
    assert_allclose(Xproj, expected, atol=ATOL, rtol=RTOL)

    print("  2. Check that the training mean projects to zero.")
    mean_proj = A3codes.projPCA(mu.T, mu, U)
    assert_allclose(mean_proj, np.zeros((1, 2)), atol=ATOL)

    print("  3. Check reconstruction when all directions are retained.")
    d = Xtrain.shape[1]
    U_full, mu_full = A3codes.PCA(Xtrain, d)

    Xproj_full = A3codes.projPCA(Xtest, mu_full, U_full)
    X_reconstructed = Xproj_full @ U_full + mu_full.T

    assert_allclose(X_reconstructed, Xtest, atol=ATOL, rtol=RTOL)


def testKernelPCA():
    """Q2(c): Check kernel coefficients and their normalization."""

    Xtrain, _ = makeData()

    kernels = [
        ("linear", linearKernel),
        ("Gaussian", lambda X1, X2: gaussKernel(X1, X2, 3.0)),
    ]

    for name, kernel_func in kernels:
        print(f"  Testing the {name} kernel.")

        # Try both the smallest and a larger component count.
        for k in [1, 2]:
            A = A3codes.kernelPCA(Xtrain, k, kernel_func)

            n = Xtrain.shape[0]
            assert A.shape == (k, n)
            assert np.all(np.isfinite(A)), "A contains NaN or infinity."

            K = kernel_func(Xtrain, Xtrain)
            K_tilde = centerTrainingKernel(K)

            # The corresponding feature-space directions have unit length.
            assert_allclose(
                A @ K_tilde @ A.T,
                np.eye(k),
                atol=ATOL,
                rtol=RTOL,
            )

            # Recover each row's eigenvalue from its coefficient norm.
            recovered_values = 1.0 / np.sum(A * A, axis=1)
            expected_values = np.linalg.eigvalsh(K_tilde)[-k:]

            assert_allclose(
                np.sort(recovered_values),
                expected_values,
                atol=ATOL,
                rtol=RTOL,
            )

            # Verify that each coefficient row satisfies the eigen-equation.
            assert_allclose(
                K_tilde @ A.T,
                A.T * recovered_values,
                atol=ATOL,
                rtol=RTOL,
            )

    print("  Check integer input conversion before kernel calculation.")
    X_integer = np.rint(Xtrain * 10).astype(np.int16)

    A = A3codes.kernelPCA(X_integer, 2, linearKernel)
    X_float = X_integer.astype(float)
    K_tilde = centerTrainingKernel(linearKernel(X_float, X_float))

    assert np.all(np.isfinite(A))
    assert_allclose(A @ K_tilde @ A.T, np.eye(2), atol=ATOL, rtol=RTOL)


def testProjKernelPCA():
    """Q2(d): Check centering and projection for new examples."""

    Xtrain, Xtest = makeData()
    k = 2

    kernels = [
        ("linear", linearKernel),
        ("Gaussian", lambda X1, X2: gaussKernel(X1, X2, 3.0)),
    ]

    for name, kernel_func in kernels:
        print(f"  Compare {name}-kernel projections with the formula.")

        A = A3codes.kernelPCA(Xtrain, k, kernel_func)

        Xproj = A3codes.projKernelPCA(
            Xtest, Xtrain, kernel_func, A
        )

        K_te_tr = kernel_func(Xtest, Xtrain)
        K_tr_tr = kernel_func(Xtrain, Xtrain)

        K_tilde_te_tr = centerTestKernel(K_te_tr, K_tr_tr)
        expected = K_tilde_te_tr @ A.T

        assert Xproj.shape == (Xtest.shape[0], k)
        assert_allclose(Xproj, expected, atol=ATOL, rtol=RTOL)

        print("  Check projection of the training examples themselves.")
        train_proj = A3codes.projKernelPCA(
            Xtrain, Xtrain, kernel_func, A
        )

        assert_allclose(
            train_proj,
            centerTrainingKernel(K_tr_tr) @ A.T,
            atol=ATOL,
            rtol=RTOL,
        )

        print("  Check that one point's projection is batch-independent.")
        one_proj = A3codes.projKernelPCA(
            Xtest[:1], Xtrain, kernel_func, A
        )

        assert_allclose(one_proj, Xproj[:1], atol=ATOL, rtol=RTOL)

    print("  Compare linear-kernel projection with ordinary PCA projection.")
    A = A3codes.kernelPCA(Xtrain, k, linearKernel)
    U, mu = A3codes.PCA(Xtrain, k)

    X_tilde = Xtrain - mu.T
    U_kernel = A @ X_tilde

    # Compare subspaces without assuming the same signs or component order.
    assert_allclose(
        U_kernel.T @ U_kernel,
        U.T @ U,
        atol=ATOL,
        rtol=RTOL,
    )

    kernel_proj = A3codes.projKernelPCA(
        Xtest, Xtrain, linearKernel, A
    )

    # Use the directions induced by A for an exact coordinate comparison.
    ordinary_proj = A3codes.projPCA(Xtest, mu, U_kernel)

    assert_allclose(kernel_proj, ordinary_proj, atol=ATOL, rtol=RTOL)


def printAccuracyTable(title, acc):
    """Print a Q2 accuracy matrix using the required row/column layout."""

    print(f"\n{title}")
    print(f"{'Dim k':>8} {'Model 1':>12} {'Model 2':>12}")
    print("-" * 34)

    for i, k in enumerate([1, 2]):
        print(f"{k:>8} {acc[i, 0]:>11.2%} {acc[i, 1]:>11.2%}")


def testExperimentsPCA():
    """Q2(e): Run the actual experiment and validate its outputs."""

    print("  Run synClsExperimentsPCA using its full experiment settings.")
    train_acc, test_acc = A3codes.synClsExperimentsPCA()

    for name, acc in [("training", train_acc), ("test", test_acc)]:
        assert isinstance(acc, np.ndarray), f"{name} output must be an array."
        assert acc.shape == (2, 2), f"{name} output must have shape (2, 2)."
        assert np.all(np.isfinite(acc)), f"{name} accuracies are not finite."
        assert np.all((acc >= 0) & (acc <= 1)), (
            f"{name} accuracies must be fractions between 0 and 1."
        )

    printAccuracyTable("Table 3: Average training accuracies", train_acc)
    printAccuracyTable("Table 4: Average test accuracies", test_acc)


def main():
    parser = argparse.ArgumentParser(description="Test Assignment 3, Q2.")
    parser.add_argument(
        "--skip-experiments",
        action="store_true",
        help="Skip the longer 100-run Q2(e) experiment.",
    )
    args = parser.parse_args()

    tests = [
        ("Q2(a): PCA", testPCA),
        ("Q2(b): PCA projection", testProjPCA),
        ("Q2(c): Kernel PCA", testKernelPCA),
        ("Q2(d): Kernel PCA projection", testProjKernelPCA),
    ]

    if not args.skip_experiments:
        tests.append(("Q2(e): PCA classification experiment", testExperimentsPCA))

    failures = 0

    for title, test_function in tests:
        print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")

        try:
            test_function()
        except Exception:
            failures += 1
            print(f"FAIL: {title}")
            traceback.print_exc()
        else:
            print(f"PASS: {title}")

    print("\nQ2(f): Written discussion")
    print("Compare k=1 and k=2 for each model using your actual tables.")
    print("Discuss training/test differences and possible information loss.")

    print(f"\nSummary: {len(tests) - failures} passed; {failures} failed.")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()