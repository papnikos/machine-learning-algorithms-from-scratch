import cvxopt
import cvxopt.solvers
import numpy as np

from .kernels import linear_kernel

cvxopt.solvers.options["show_progress"] = False


class KernelSVM:
    def __init__(self, kernel=linear_kernel, C=None, tolerance=1e-5):
        self.kernel = kernel
        self.C = None if C is None else float(C)
        self.tolerance = tolerance
        self.a = None
        self.sv = None
        self.sv_y = None
        self.b = None
        self.w = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if set(np.unique(y)) != {-1.0, 1.0}:
            raise ValueError("y must contain only -1 and 1.")

        n_samples, n_features = X.shape
        gram_matrix = np.zeros((n_samples, n_samples), dtype=float)

        for i in range(n_samples):
            for j in range(n_samples):
                gram_matrix[i, j] = self.kernel(X[i], X[j])

        P = cvxopt.matrix(np.outer(y, y) * gram_matrix, tc="d")
        q = cvxopt.matrix(-np.ones(n_samples), tc="d")
        A = cvxopt.matrix(y, (1, n_samples), tc="d")
        b = cvxopt.matrix(0.0, tc="d")

        if self.C is None:
            G = cvxopt.matrix(-np.eye(n_samples), tc="d")
            h = cvxopt.matrix(np.zeros(n_samples), tc="d")
        else:
            G = cvxopt.matrix(np.vstack((-np.eye(n_samples), np.eye(n_samples))), tc="d")
            h = cvxopt.matrix(np.hstack((np.zeros(n_samples), np.ones(n_samples) * self.C)), tc="d")

        solution = cvxopt.solvers.qp(P, q, G, h, A, b)
        multipliers = np.ravel(solution["x"])

        support_mask = multipliers > self.tolerance
        support_indices = np.arange(len(multipliers))[support_mask]

        self.a = multipliers[support_mask]
        self.sv = X[support_mask]
        self.sv_y = y[support_mask]

        self.b = 0.0
        for idx, sample_index in enumerate(support_indices):
            self.b += self.sv_y[idx]
            self.b -= np.sum(self.a * self.sv_y * gram_matrix[sample_index, support_mask])
        self.b /= len(self.a)

        if self.kernel is linear_kernel:
            self.w = np.zeros(n_features, dtype=float)
            for idx in range(len(self.a)):
                self.w += self.a[idx] * self.sv_y[idx] * self.sv[idx]
        else:
            self.w = None

        return self

    def project(self, X):
        if self.sv is None:
            raise ValueError("Fit the model before calling project().")

        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        if self.w is not None:
            return X @ self.w + self.b

        projections = np.zeros(len(X), dtype=float)
        for i, x_i in enumerate(X):
            score = 0.0
            for multiplier, sv_y, sv_x in zip(self.a, self.sv_y, self.sv):
                score += multiplier * sv_y * self.kernel(x_i, sv_x)
            projections[i] = score
        return projections + self.b

    def predict(self, X):
        predictions = np.sign(self.project(X))
        predictions[predictions == 0] = 1
        return predictions.astype(int)

    def score(self, X, y):
        y = np.asarray(y, dtype=int)
        predictions = self.predict(X)
        return float(np.mean(predictions == y))
