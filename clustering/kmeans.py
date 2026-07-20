import numpy as np


class KMeans:
    def __init__(self, n_clusters=3, max_iter=100, tol=1e-4, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids = None
        self.labels_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if len(X) < self.n_clusters:
            raise ValueError("n_clusters cannot be larger than the number of samples.")

        rng = np.random.default_rng(self.random_state)
        initial_indices = rng.choice(len(X), size=self.n_clusters, replace=False)
        centroids = X[initial_indices].copy()

        for _ in range(self.max_iter):
            labels = self._assign_clusters(X, centroids)
            new_centroids = centroids.copy()

            for cluster_id in range(self.n_clusters):
                members = X[labels == cluster_id]
                if len(members) > 0:
                    new_centroids[cluster_id] = members.mean(axis=0)

            shift = np.max(np.linalg.norm(new_centroids - centroids, axis=1))
            centroids = new_centroids

            if shift <= self.tol:
                break

        self.centroids = centroids
        self.labels_ = self._assign_clusters(X, self.centroids)
        return self

    def predict(self, X):
        if self.centroids is None:
            raise ValueError("Fit the model before calling predict().")

        X = np.asarray(X, dtype=float)
        return self._assign_clusters(X, self.centroids)

    def _assign_clusters(self, X, centroids):
        distances = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        return np.argmin(distances, axis=1)
