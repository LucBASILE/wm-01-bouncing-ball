import matplotlib.pyplot as plt


def plot_metrics(metrics: dict, save_path: str | None = None):
    epochs = range(1, len(metrics["train_loss"]) + 1)
    names = [("loss", "Total loss"), ("bce", "Reconstruction (BCE)"), ("kl", "KL divergence")]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, (key, title) in zip(axes, names):
        ax.plot(epochs, metrics[f"train_{key}"], label="Train")
        ax.plot(epochs, metrics[f"val_{key}"], label="Validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150)

    plt.show()