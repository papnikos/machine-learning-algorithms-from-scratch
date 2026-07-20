from functools import partial
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from svm.data import (
    generate_linearly_separable_data,
    generate_nonlinear_data,
    generate_overlapping_linear_data,
    split_train_test,
)
from svm.kernel_svm import KernelSVM
from svm.kernels import linear_kernel, polynomial_kernel


def plot_decision_surface(ax, model, X_train, y_train, title):
    x_min, x_max = X_train[:, 0].min() - 1.0, X_train[:, 0].max() + 1.0
    y_min, y_max = X_train[:, 1].min() - 1.0, X_train[:, 1].max() + 1.0

    grid_x, grid_y = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200),
    )
    grid_points = np.c_[grid_x.ravel(), grid_y.ravel()]
    decision_values = model.project(grid_points).reshape(grid_x.shape)

    ax.contour(grid_x, grid_y, decision_values, levels=[-1, 0, 1], colors=["grey", "black", "grey"], linewidths=1)
    ax.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1], color="tab:red", s=35, label="Class +1")
    ax.scatter(X_train[y_train == -1, 0], X_train[y_train == -1, 1], color="tab:blue", s=35, label="Class -1")
    ax.scatter(model.sv[:, 0], model.sv[:, 1], s=90, facecolors="none", edgecolors="green", label="Support vectors")
    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")


def main():
    output_dir = ROOT / "docs"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "kernel-svm-examples.png"

    X1, y1, X2, y2 = generate_linearly_separable_data(random_state=42)
    X_train_linear, y_train_linear, X_test_linear, y_test_linear = split_train_test(X1, y1, X2, y2)
    linear_model = KernelSVM(kernel=linear_kernel).fit(X_train_linear, y_train_linear)

    X1, y1, X2, y2 = generate_overlapping_linear_data(random_state=7)
    X_train_soft, y_train_soft, X_test_soft, y_test_soft = split_train_test(X1, y1, X2, y2)
    soft_margin_model = KernelSVM(kernel=linear_kernel, C=1.0).fit(X_train_soft, y_train_soft)

    X1, y1, X2, y2 = generate_nonlinear_data(random_state=21)
    X_train_poly, y_train_poly, X_test_poly, y_test_poly = split_train_test(X1, y1, X2, y2)
    polynomial_model = KernelSVM(kernel=partial(polynomial_kernel, degree=3), C=1.0).fit(X_train_poly, y_train_poly)

    print("Linear separable accuracy:", f"{linear_model.score(X_test_linear, y_test_linear):.3f}")
    print("Soft-margin accuracy:", f"{soft_margin_model.score(X_test_soft, y_test_soft):.3f}")
    print("Polynomial kernel accuracy:", f"{polynomial_model.score(X_test_poly, y_test_poly):.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    plot_decision_surface(axes[0], linear_model, X_train_linear, y_train_linear, "Linear kernel")
    plot_decision_surface(axes[1], soft_margin_model, X_train_soft, y_train_soft, "Soft-margin linear kernel")
    plot_decision_surface(axes[2], polynomial_model, X_train_poly, y_train_poly, "Polynomial kernel")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3)
    fig.suptitle("SVM decision boundaries on synthetic datasets")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_path, dpi=180)
    print(f"Saved plot to: {output_path}")


if __name__ == "__main__":
    main()
