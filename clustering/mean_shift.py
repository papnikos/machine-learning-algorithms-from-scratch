import numpy as np


class MeanShift:
    def __init__(self, bandwidth=1.5, max_iter=50, merge_tol=1e-3):
        self.bandwidth = bandwidth
        self.max_iter = max_iter
        self.merge_tol = merge_tol
        self.centroids = None
        self.labels_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if len(X) == 0:
            raise ValueError("X cannot be empty.")

        centroids = X.copy()

        for _ in range(self.max_iter):
            updated_centroids = []

            for centroid in centroids:
                distances = np.linalg.norm(X - centroid, axis=1)
                neighbors = X[distances <= self.bandwidth]
                if len(neighbors) == 0:
                    updated_centroids.append(centroid)
                else:
                    updated_centroids.append(neighbors.mean(axis=0))

            new_centroids = self._merge_close_centroids(np.asarray(updated_centroids))

            if self._has_converged(centroids, new_centroids):
                centroids = new_centroids
                break

            centroids = new_centroids

        self.centroids = centroids
        self.labels_ = self.predict(X)
        return self

    def predict(self, X):
        if self.centroids is None:
            raise ValueError("Fit the model before calling predict().")

        X = np.asarray(X, dtype=float)
        distances = np.linalg.norm(X[:, None, :] - self.centroids[None, :, :], axis=2)
        return np.argmin(distances, axis=1)

    def _merge_close_centroids(self, centroids):
        unique_centroids = []

        for centroid in centroids:
            if not unique_centroids:
                unique_centroids.append(centroid)
                continue

            distances = [np.linalg.norm(centroid - saved) for saved in unique_centroids]
            if min(distances) > self.merge_tol:
                unique_centroids.append(centroid)

        return np.asarray(unique_centroids)

    def _has_converged(self, old_centroids, new_centroids):
        if len(old_centroids) != len(new_centroids):
            return False

        old_sorted = old_centroids[np.lexsort(old_centroids.T[::-1])]
        new_sorted = new_centroids[np.lexsort(new_centroids.T[::-1])]
        return np.allclose(old_sorted, new_sorted, atol=self.merge_tol)
