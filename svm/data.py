import numpy as np


def generate_linearly_separable_data(random_state=42, n_samples_per_class=100):
    rng = np.random.default_rng(random_state)
    mean1 = np.array([0.0, 2.0])
    mean2 = np.array([2.0, 0.0])
    covariance = np.array([[0.8, 0.6], [0.6, 0.8]])

    X1 = rng.multivariate_normal(mean1, covariance, n_samples_per_class)
    X2 = rng.multivariate_normal(mean2, covariance, n_samples_per_class)
    y1 = np.ones(len(X1), dtype=int)
    y2 = -np.ones(len(X2), dtype=int)
    return X1, y1, X2, y2


def generate_overlapping_linear_data(random_state=42, n_samples_per_class=100):
    rng = np.random.default_rng(random_state)
    mean1 = np.array([0.0, 2.0])
    mean2 = np.array([2.0, 0.0])
    covariance = np.array([[1.5, 1.0], [1.0, 1.5]])

    X1 = rng.multivariate_normal(mean1, covariance, n_samples_per_class)
    X2 = rng.multivariate_normal(mean2, covariance, n_samples_per_class)
    y1 = np.ones(len(X1), dtype=int)
    y2 = -np.ones(len(X2), dtype=int)
    return X1, y1, X2, y2


def generate_nonlinear_data(random_state=42, n_samples_per_group=50):
    rng = np.random.default_rng(random_state)
    covariance = np.array([[1.0, 0.8], [0.8, 1.0]])

    X1_a = rng.multivariate_normal([-1.0, 2.0], covariance, n_samples_per_group)
    X1_b = rng.multivariate_normal([4.0, -4.0], covariance, n_samples_per_group)
    X2_a = rng.multivariate_normal([1.0, -1.0], covariance, n_samples_per_group)
    X2_b = rng.multivariate_normal([-4.0, 4.0], covariance, n_samples_per_group)

    X1 = np.vstack((X1_a, X1_b))
    X2 = np.vstack((X2_a, X2_b))
    y1 = np.ones(len(X1), dtype=int)
    y2 = -np.ones(len(X2), dtype=int)
    return X1, y1, X2, y2


def split_train_test(X1, y1, X2, y2, train_ratio=0.9):
    split_1 = int(len(X1) * train_ratio)
    split_2 = int(len(X2) * train_ratio)

    X_train = np.vstack((X1[:split_1], X2[:split_2]))
    y_train = np.hstack((y1[:split_1], y2[:split_2]))
    X_test = np.vstack((X1[split_1:], X2[split_2:]))
    y_test = np.hstack((y1[split_1:], y2[split_2:]))
    return X_train, y_train, X_test, y_test
