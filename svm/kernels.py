import numpy as np


def linear_kernel(x1, x2):
    return np.dot(x1, x2)


def polynomial_kernel(x1, x2, degree=3):
    return (1.0 + np.dot(x1, x2)) ** degree


def rbf_kernel(x1, x2, sigma=5.0):
    return np.exp(-np.linalg.norm(x1 - x2) ** 2 / (2.0 * sigma ** 2))
