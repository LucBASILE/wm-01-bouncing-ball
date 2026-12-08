import matplotlib.pyplot as plt

TITLES = {"loss": "Total loss", "bce": "Reconstruction (BCE)", "kl": "KL divergence"}


def plot_metrics(metrics: dict, save_path: str | None = None, show: bool = True):
    names = [key.removeprefix("train_") for key in metrics if key.startswith("train_")]
    epochs = range(1, len(metrics[f"train_{names[0]}"]) + 1)

    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4), squeeze=False)

    for ax, name in zip(axes[0], names):
        ax.plot(epochs, metrics[f"train_{name}"], label="Train")
        if f"val_{name}" in metrics:
            ax.plot(epochs, metrics[f"val_{name}"], label="Validation")
        ax.set_title(TITLES.get(name, name))
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)