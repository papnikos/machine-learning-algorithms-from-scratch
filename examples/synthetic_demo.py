from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clustering.kmeans import KMeans
from clustering.mean_shift import MeanShift


def plot_result(ax, X, labels, centroids, title):
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=60)
    ax.scatter(centroids[:, 0], centroids[:, 1], color="black", marker="x", s=180)
    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")


def main():
    X = np.array(
        [
            [1.0, 2.0],
            [1.5, 1.8],
            [2.0, 2.2],
            [5.0, 8.0],
            [8.0, 8.0],
            [8.5, 9.0],
            [1.0, 0.6],
            [9.0, 11.0],
        ]
    )

    kmeans = KMeans(n_clusters=2, random_state=7).fit(X)
    mean_shift = MeanShift(bandwidth=2.8).fit(X)

    output_dir = ROOT / "docs"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "synthetic-clustering-demo.png"

    print("K-Means centroids:")
    print(kmeans.centroids)
    print()
    print("Mean Shift centroids:")
    print(mean_shift.centroids)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    plot_result(axes[0], X, kmeans.labels_, kmeans.centroids, "K-Means")
    plot_result(axes[1], X, mean_shift.labels_, mean_shift.centroids, "Mean Shift")
    fig.suptitle("Clustering demo on a small synthetic dataset")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    print(f"Saved plot to: {output_path}")


if __name__ == "__main__":
    main()
