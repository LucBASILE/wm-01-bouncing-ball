import json
import os
import torch

from convvae import ConvVAE
from create_dataset import BallsDataset
from draw_graph import plot_metrics
from torch.nn import functional as F
from torch.utils.data import DataLoader

DEVICE = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

def vae_loss(x_hat, mu, logvar, X, beta=1):
    bce = F.binary_cross_entropy(x_hat, X, reduction="sum") / len(X)
    kl = torch.sum((-0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar)))) / len(X)

    return bce + beta * kl, bce, kl


def eval_loop(model, dataloader: DataLoader, loss_fn):
    total_loss = 0
    total_bce = 0
    total_kl = 0

    model.eval()
    with torch.no_grad():
        for X, _ in dataloader:
            X = X.to(DEVICE)

            x_hat, mu, logvar = model(X)
            loss, bce, kl = loss_fn(x_hat, mu, logvar, X)

            total_bce += bce.item()
            total_kl += kl.item() 
            total_loss += loss.item()
    
    mean_bce = total_bce / len(dataloader)
    mean_kl = total_kl / len(dataloader)
    mean_loss = total_loss / len(dataloader)

    return {"loss": mean_loss, "bce": mean_bce, "kl": mean_kl}




def train_loop(model, dataloader, loss_fn, optimizer):
    size = len(dataloader.dataset)

    model.train()
    total_bce = 0
    total_kl = 0
    total_loss = 0

    for batch, (X, _) in enumerate(dataloader):
        X = X.to(DEVICE)

        x_hat, mu, logvar  = model(X)
        loss, bce, kl = loss_fn(x_hat, mu, logvar, X)

        total_bce += bce.item()
        total_kl += kl.item() 
        total_loss += loss.item()

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss_value, current = loss.item(), batch * dataloader.batch_size + len(X)
            print(f"loss: {loss_value:>7f}  [{current:>5d}/{size:>5d}] | bce: [{bce.item():>7.2f}] | kl: [{kl.item():>7.2f}]")
    
    mean_bce = total_bce / len(dataloader)
    mean_kl = total_kl / len(dataloader)
    mean_loss = total_loss / len(dataloader)

    return {"loss": mean_loss, "bce": mean_bce, "kl": mean_kl}



def train_model():
    BATCH_SIZE = 64
    SEED = 42
    LEARNING_RATE = 1e-3
    EPOCH = 20

    os.makedirs("checkpoints", exist_ok=True)

    torch.manual_seed(SEED)

    # Load data
    train_dataset = BallsDataset("./data/train_dataset.npz")
    validation_dataset = BallsDataset("./data/validation_dataset.npz")

    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    validation_dataloader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = ConvVAE().to(DEVICE)
    loss_fn = vae_loss
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    metrics = {
        "train_loss": [],
        "train_bce": [],
        "train_kl": [],
        "val_loss": [],
        "val_bce": [],
        "val_kl": []
    }

    for i in range(EPOCH):
        print(f"EPOCHS: {i + 1}")
        train_result = train_loop(model, train_dataloader, loss_fn, optimizer)

        val_result = eval_loop(model, validation_dataloader, loss_fn)

        print(f"===Train=== loss: {train_result["loss"]:.2f} | bce: {train_result["bce"]:.2f} | kl: {train_result["kl"]:.2f}")
        print(f"===Val=== loss: {val_result["loss"]:.2f} | bce: {val_result["bce"]:.2f} | kl: {val_result["kl"]:.2f}")

        for key, value in train_result.items():
            metrics[f"train_{key}"].append(value)
        
        for key, value in val_result.items():
            metrics[f"val_{key}"].append(value)
    
    torch.save(model.state_dict(), "./checkpoints/vae_save.pt")
    
    with open("checkpoints/vae_metrics.json", "w", encoding="utf-8") as fd:
        json.dump(metrics, fd, indent=4, ensure_ascii=False)
    
    plot_metrics(metrics, "checkpoints/vae_metrics_graph.png")


if __name__ == "__main__":
    train_model()

