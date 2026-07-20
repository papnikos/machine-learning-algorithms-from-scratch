import numpy as np


class BruteForceLinearSVM:
    def __init__(self):
        self.w = None
        self.b = None
        self.min_feature_value = None
        self.max_feature_value = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2 or X.shape[1] != 2:
            raise ValueError("BruteForceLinearSVM expects a 2D feature matrix with exactly 2 columns.")
        if set(np.unique(y)) != {-1.0, 1.0}:
            raise ValueError("y must contain only -1 and 1.")

        self.min_feature_value = float(np.min(X))
        self.max_feature_value = float(np.max(X))
        max_abs_value = max(abs(self.min_feature_value), abs(self.max_feature_value), 1.0)

        transforms = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)
        step_sizes = [max_abs_value * 0.1, max_abs_value * 0.01, max_abs_value * 0.001]
        b_range_multiple = 5
        b_multiple = 5
        latest_optimum = max_abs_value * 10.0

        for step in step_sizes:
            opt_dict = {}
            w = np.array([latest_optimum, latest_optimum], dtype=float)

            optimized = False
            while not optimized:
                b_values = np.arange(
                    -max_abs_value * b_range_multiple,
                    max_abs_value * b_range_multiple,
                    step * b_multiple,
                )

                for b in b_values:
                    for transform in transforms:
                        w_t = w * transform
                        constraints = y * (X @ w_t + b)
                        if np.all(constraints >= 1):
                            opt_dict[np.linalg.norm(w_t)] = (w_t.copy(), float(b))

                if w[0] < 0:
                    optimized = True
                else:
                    w = w - step

            if not opt_dict:
                raise ValueError("No separating hyperplane was found for this dataset.")

            best_norm = min(opt_dict)
            self.w, self.b = opt_dict[best_norm]
            latest_optimum = self.w[0] + step * 2

        return self

    def decision_function(self, X):
        if self.w is None or self.b is None:
            raise ValueError("Fit the model before calling decision_function().")

        X = np.asarray(X, dtype=float)
        return X @ self.w + self.b

    def predict(self, X):
        decisions = self.decision_function(X)
        predictions = np.sign(decisions)
        predictions[predictions == 0] = 1
        return predictions.astype(int)
