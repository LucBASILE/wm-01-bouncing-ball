import json
import os
import torch

from autoencoder import ae_loss, ae_train_loop, ae_eval_loop
from collections import defaultdict
from convvae import ConvAutoEncoder, ConvVAE
from create_dataset import BallsDataset
from draw_graph import plot_metrics
from functools import partial
from torch.utils.data import DataLoader
from vae import vae_loss, vae_train_loop, vae_eval_loop

DEVICE = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"


def run_training(model, loss_fn, train_fn, eval_fn, run_name, train_dataloader, validation_dataloader):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    metrics = defaultdict(list)

    print(f"START {run_name} training")

    for i in range(EPOCH):
        train_result = train_fn(model, train_dataloader, loss_fn, optimizer)
        val_result = eval_fn(model, validation_dataloader, loss_fn)

        train_line = " | ".join(f"{key}: {value:.2f}" for key, value in train_result.items())
        val_line = " | ".join(f"{key}: {value:.2f}" for key, value in val_result.items())
        print(f"[{run_name}] epoch {i + 1}/{EPOCH} — train {train_line} — val {val_line}")

        for key, value in train_result.items():
            metrics[f"train_{key}"].append(value)
        for key, value in val_result.items():
            metrics[f"val_{key}"].append(value)

    torch.save(model.state_dict(), f"checkpoints/{run_name}_save.pt")

    with open(f"checkpoints/{run_name}_metrics.json", "w", encoding="utf-8") as fd:
        json.dump(metrics, fd, indent=4)

    plot_metrics(metrics, f"checkpoints/{run_name}_metrics_graph.png", show=False)


if __name__ == "__main__":
    BATCH_SIZE = 64
    SEED = 42
    LEARNING_RATE = 1e-3
    EPOCH = 20
    MODE_VAE = True
    BETAS = [1, 5, 15, 30, 100]

    os.makedirs("checkpoints", exist_ok=True)

    train_dataset = BallsDataset("./data/train_dataset.npz")
    validation_dataset = BallsDataset("./data/validation_dataset.npz")
    validation_dataloader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False)

    if MODE_VAE:
        for beta in BETAS:
            torch.manual_seed(SEED)
            train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
            model = ConvVAE().to(DEVICE)
            run_training(
                model,
                partial(vae_loss, beta=beta),
                vae_train_loop,
                vae_eval_loop,
                f"{model.name}_beta{beta}",
                train_dataloader,
                validation_dataloader,
            )
    else:
        torch.manual_seed(SEED)
        train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        model = ConvAutoEncoder().to(DEVICE)
        run_training(model, ae_loss, ae_train_loop, ae_eval_loop, model.name, train_dataloader, validation_dataloader)