import matplotlib.pyplot as plt
import numpy as np

def analyse_dataset():
    # Load data
    data = np.load("data/train_dataset.npz")
    images = data["images_dataset"]
    coordinates = data["coordinates_dataset"]

    # Plot images
    fig, axes = plt.subplots(5, 6, figsize=(12, 10))
    for idx, ax in enumerate(axes.flat):
        ax.imshow(images[idx], cmap="gray", vmin=0, vmax=1)
        ax.scatter(coordinates[idx, 0], coordinates[idx, 1])
        ax.set_title(f"({coordinates[idx, 0]:.1f}, {coordinates[idx, 1]:.1f})")
        ax.axis("off")
    plt.tight_layout()
    plt.show()

    # Scatter plot of ball positions
    plt.scatter(coordinates[:, 0], coordinates[:, 1], s=1, alpha=0.3)
    plt.gca().set_aspect("equal")
    plt.show()

    # Histogram of pixel sums
    plt.hist(images.sum(axis=(1, 2)))
    plt.show()

if __name__ == "__main__":
    analyse_dataset()