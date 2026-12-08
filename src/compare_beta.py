import matplotlib.pyplot as plt
import torch

from convvae import ConvVAE
from create_dataset import BallsDataset

DEVICE = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
BETAS = [1, 5, 15, 30, 100]
N_RECON = 6


def load_vae(beta):
    model = ConvVAE().to(DEVICE)
    model.load_state_dict(torch.load(f"checkpoints/vae_beta{beta}_save.pt", weights_only=True, map_location=DEVICE))
    model.eval()
    return model


def kl_per_dim(mu, logvar):
    """KL of each latent dimension, averaged over images: (N, 2) -> (2,)."""
    return (-0.5 * (1 + logvar - mu ** 2 - logvar.exp())).mean(dim=0)


def ball_centroid(images):
    """Center of mass of each image: (N, 32, 32) -> (N, 2) as (x, y)."""
    size = images.shape[-1]
    ys, xs = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    total = images.sum(dim=(1, 2))
    return torch.stack([(images * xs).sum(dim=(1, 2)) / total, (images * ys).sum(dim=(1, 2)) / total], dim=1)


def reconstruction_strip(originals, reconstructions):
    """Originals on the top row, reconstructions below: (N, 32, 32) x 2 -> (64, N * 32)."""
    top = torch.cat(list(originals), dim=1)
    bottom = torch.cat(list(reconstructions), dim=1)
    return torch.cat([top, bottom], dim=0)


if __name__ == "__main__":
    dataset = BallsDataset("./data/validation_dataset.npz")
    images = dataset.data.to(DEVICE)
    positions = dataset.labels
    indices = torch.arange(N_RECON) * (len(dataset) // N_RECON)  # same images for every beta

    fig, axes = plt.subplots(
        len(BETAS), 3, figsize=(16, 3.4 * len(BETAS)), gridspec_kw={"width_ratios": [2, 1, 1]}
    )

    for row, beta in zip(axes, BETAS):
        model = load_vae(beta)

        with torch.no_grad():
            mu, logvar = model.encode(images)
            x_hat = model.decode(mu)

        kl = kl_per_dim(mu, logvar).cpu()
        x_hat = x_hat.cpu().squeeze(1)
        error = (ball_centroid(x_hat) - positions).norm(dim=1).mean()
        mu = mu.cpu()

        strip = reconstruction_strip(images[indices].cpu().squeeze(1), x_hat[indices])
        row[0].imshow(strip, cmap="gray", vmin=0, vmax=1)
        row[0].set_title(
            f"β = {beta} — KL per dim: {kl[0]:.2f} / {kl[1]:.2f} — mean error {error:.2f} px", loc="left"
        )
        row[0].axis("off")

        for ax, index, name in zip(row[1:], [0, 1], ["x", "y"]):
            ax.scatter(mu[:, 0], mu[:, 1], c=positions[:, index], cmap="viridis", s=2)
            ax.set_title(f"z colored by true {name}")
            ax.set_aspect("equal")
            ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("checkpoints/vae_beta_comparison.png", dpi=150)
    plt.show()