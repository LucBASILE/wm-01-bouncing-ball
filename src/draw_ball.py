import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from convvae import ConvVAE
from create_dataset import BallsDataset

DEVICE = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

def plot_latent_manifold(model, save_path: str | None = None):
    n_steps = 12
    coord = torch.linspace(-3, 3, steps=n_steps)
    grid_x, grid_y = torch.meshgrid(coord, coord, indexing="xy")
    coordinates = torch.stack((torch.flatten(grid_x), torch.flatten(grid_y)), dim=1).to(DEVICE)

    with torch.no_grad():
        images = model.decode(coordinates).squeeze(dim=1)

    pad = 1
    images = F.pad(images, (pad, pad, pad, pad), mode="constant", value=0.3)
    cell_size = 32 + 2 * pad

    images = images.view(n_steps, n_steps, cell_size, cell_size)    
    mosaic = torch.permute(images, (0, 2, 1, 3)).reshape(n_steps * cell_size, n_steps * cell_size)    
    
    images = images.detach().cpu()

    plt.figure(figsize=(8, 8))
    plt.imshow(mosaic.cpu(), cmap="gray")

    ticks = [i * cell_size + cell_size / 2 for i in range(n_steps)]
    labels = [f"{val:.1f}" for val in coord]

    plt.xticks(ticks, labels, rotation=45)
    plt.yticks(ticks, labels)
    plt.xlabel("μ₁")
    plt.ylabel("μ₂")
    plt.title("Latent space (12 x 12)")
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150)

    plt.show()

def plot_latent_space(mu, positions, save_path: str | None = None):
    mu = mu.detach().cpu()
    positions = positions.detach().cpu()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, index, name in zip(axes, [0, 1], ["x", "y"]):
        scatter = ax.scatter(mu[:, 0], mu[:, 1], c=positions[:, index], cmap="viridis", s=4)
        ax.set_title(f"Latent space colored by true {name}")
        ax.set_xlabel("μ₁")
        ax.set_ylabel("μ₂")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        fig.colorbar(scatter, ax=ax, label=f"true {name} (px)")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150)

    plt.show()

def ball_centroid(images):
    """Center of mass of each image: (N, 32, 32) -> (N, 2) as (x, y)."""
    size = images.shape[-1]
    ys, xs = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    total = images.sum(dim=(1, 2))
    x = (images * xs).sum(dim=(1, 2)) / total
    y = (images * ys).sum(dim=(1, 2)) / total
    return torch.stack([x, y], dim=1)


def plot_reconstructions(originals, reconstructions, true_positions, save_path: str | None = None):
    originals = originals.detach().cpu().squeeze(1)
    reconstructions = reconstructions.detach().cpu().squeeze(1)
    true_positions = true_positions.detach().cpu()
    recon_positions = ball_centroid(reconstructions)
    errors = (recon_positions - true_positions).norm(dim=1)
    n = len(originals)

    fig, axes = plt.subplots(2, n, figsize=(2 * n, 5))

    for i in range(n):
        tx, ty = true_positions[i]
        rx, ry = recon_positions[i]

        axes[0, i].imshow(originals[i], cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(f"({tx:.1f}, {ty:.1f})", fontsize=9)

        axes[1, i].imshow(reconstructions[i], cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_title(f"({rx:.1f}, {ry:.1f})\nerr {errors[i]:.2f} px", fontsize=9)

        axes[0, i].axis("off")
        axes[1, i].axis("off")

    fig.suptitle(f"Original (top) vs reconstruction (bottom) — mean error {errors.mean():.2f} px")
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150)

    plt.show()

def load_vae_model():
    model = ConvVAE().to(DEVICE)
    model.load_state_dict(torch.load("checkpoints/vae_save.pt", weights_only=True, map_location=DEVICE))
    model.eval()

    return model

if __name__ == "__main__":

    model = load_vae_model()

    validation_dataset = BallsDataset("./data/validation_dataset.npz")
    indices = torch.randperm(len(validation_dataset))[:8]
    batch = torch.stack([validation_dataset[i][0] for i in indices]).to(DEVICE)
    positions = torch.stack([validation_dataset[i][1] for i in indices])

    with torch.no_grad():
        mu, _ = model.encode(batch)
        x_hat = model.decode(mu)
    plot_reconstructions(batch, x_hat, positions, "checkpoints/vae_reconstructions.png")

    images = validation_dataset.data.to(DEVICE)
    positions = validation_dataset.labels

    with torch.no_grad():
        mu, _ = model.encode(images)
    plot_latent_space(mu, positions, "checkpoints/vae_latent_space.png")

    plot_latent_manifold(model, "checkpoints/latent_manifold.png")
