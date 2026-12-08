import matplotlib.pyplot as plt
import torch

from convvae import ConvAutoEncoder, ConvVAE
from create_dataset import BallsDataset

DEVICE = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

# Model to visualize: ConvVAE with RUN_NAME = "vae_beta1", or ConvAutoEncoder with RUN_NAME = "autoencoder"
MODEL_CLASS = ConvVAE
RUN_NAME = "vae_beta1"

def plot_latent_manifold(model, z, n_steps: int = 20, save_path: str | None = None):
    z = z.detach().cpu()
    z_min, z_max = z.min(dim=0).values, z.max(dim=0).values

    z1 = torch.linspace(z_min[0], z_max[0], steps=n_steps)
    z2 = torch.linspace(z_max[1], z_min[1], steps=n_steps)

    grid_z2, grid_z1 = torch.meshgrid(z2, z1, indexing="ij")
    grid = torch.stack([grid_z1.flatten(), grid_z2.flatten()], dim=1).to(DEVICE)

    with torch.no_grad():
        images = model.decode(grid).cpu().squeeze(1)

    size = images.shape[-1]
    mosaic = images.reshape(n_steps, n_steps, size, size).permute(0, 2, 1, 3).reshape(n_steps * size, n_steps * size)

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(mosaic, cmap="gray", vmin=0, vmax=1)

    ticks = [i * size + size / 2 for i in range(n_steps)]
    ax.set_xticks(ticks, [f"{v:.1f}" for v in z1], rotation=45)
    ax.set_yticks(ticks, [f"{v:.1f}" for v in z2])
    ax.set_xlabel("z₁")
    ax.set_ylabel("z₂")
    ax.set_title(f"Decoded latent grid ({n_steps} x {n_steps})")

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
        ax.set_xlabel("z₁")
        ax.set_ylabel("z₂")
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

def load_model(model_class, run_name):
    model = model_class().to(DEVICE)
    model.load_state_dict(torch.load(f"checkpoints/{run_name}_save.pt", weights_only=True, map_location=DEVICE))
    model.eval()

    return model

if __name__ == "__main__":

    model = load_model(MODEL_CLASS, RUN_NAME)

    validation_dataset = BallsDataset("./data/validation_dataset.npz")
    indices = torch.randperm(len(validation_dataset))[:8]
    batch = torch.stack([validation_dataset[i][0] for i in indices]).to(DEVICE)
    positions = torch.stack([validation_dataset[i][1] for i in indices])

    with torch.no_grad():
        z = model.embed(batch)
        x_hat = model.decode(z)
    plot_reconstructions(batch, x_hat, positions, f"checkpoints/{model.name}_reconstructions.png")

    images = validation_dataset.data.to(DEVICE)
    positions = validation_dataset.labels

    with torch.no_grad():
        z = model.embed(images)
    plot_latent_space(z, positions, f"checkpoints/{model.name}_latent_space.png")

    plot_latent_manifold(model, z, save_path=f"checkpoints/{model.name}_latent_manifold.png")