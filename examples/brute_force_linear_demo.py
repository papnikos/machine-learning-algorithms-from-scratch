from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from svm.brute_force_linear_svm import BruteForceLinearSVM


def hyperplane_y(x_value, w, b, level):
    return (-w[0] * x_value - b + level) / w[1]


def main():
    X = np.array(
        [
            [1.0, 7.0],
            [2.0, 8.0],
            [3.0, 8.0],
            [5.0, 1.0],
            [6.0, -1.0],
            [7.0, 3.0],
        ]
    )
    y = np.array([-1, -1, -1, 1, 1, 1])

    model = BruteForceLinearSVM().fit(X, y)

    query_points = np.array([[0, 10], [1, 3], [3, 4], [3, 5], [5, 5], [5, 6], [6, -5], [5, 8]])
    predictions = model.predict(query_points)

    print("Model parameters:")
    print("w =", model.w)
    print("b =", model.b)
    print()
    print("Predictions:")
    for point, prediction in zip(query_points, predictions):
        print(f"{point.tolist()} -> {prediction}")

    output_dir = ROOT / "docs"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "brute-force-linear-svm.png"

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(X[y == -1, 0], X[y == -1, 1], color="tab:blue", s=90, label="Class -1")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], color="tab:red", s=90, label="Class +1")
    ax.scatter(query_points[:, 0], query_points[:, 1], c=predictions, cmap="bwr", marker="*", s=180, label="Query points")

    x_min = model.min_feature_value * 0.9
    x_max = model.max_feature_value * 1.1
    x_values = np.array([x_min, x_max])

    decision_boundary = [hyperplane_y(x, model.w, model.b, 0) for x in x_values]
    positive_margin = [hyperplane_y(x, model.w, model.b, 1) for x in x_values]
    negative_margin = [hyperplane_y(x, model.w, model.b, -1) for x in x_values]

    ax.plot(x_values, decision_boundary, "k--", label="Decision boundary")
    ax.plot(x_values, positive_margin, "k", linewidth=1)
    ax.plot(x_values, negative_margin, "k", linewidth=1)

    ax.set_title("Brute-force linear SVM on a small 2D dataset")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    print()
    print(f"Saved plot to: {output_path}")


if __name__ == "__main__":
    main()
