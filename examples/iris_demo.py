from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clustering.kmeans import KMeans
from clustering.mean_shift import MeanShift


def main():
    iris = load_iris()
    X = iris.data
    y = iris.target

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=3, random_state=42).fit(X_scaled)
    mean_shift = MeanShift(bandwidth=1.3).fit(X_scaled)

    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)

    output_dir = ROOT / "docs"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "iris-clustering-comparison.png"

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap="tab10", s=35)
    axes[0].set_title("Iris labels")

    axes[1].scatter(X_2d[:, 0], X_2d[:, 1], c=kmeans.labels_, cmap="tab10", s=35)
    axes[1].set_title("K-Means labels")

    axes[2].scatter(X_2d[:, 0], X_2d[:, 1], c=mean_shift.labels_, cmap="tab10", s=35)
    axes[2].set_title("Mean Shift labels")

    for ax in axes:
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")

    fig.suptitle("Iris clustering comparison")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)

    print(f"K-Means clusters: {len(np.unique(kmeans.labels_))}")
    print(f"Mean Shift clusters: {len(np.unique(mean_shift.labels_))}")
    print(f"Saved plot to: {output_path}")


if __name__ == "__main__":
    main()
