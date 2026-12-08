import torch

from torch.nn import functional as F
from torch.utils.data import DataLoader

DEVICE = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

def vae_loss(x_hat, mu, logvar, X, beta=1):
    bce = F.binary_cross_entropy(x_hat, X, reduction="sum") / len(X)
    kl = torch.sum((-0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar)))) / len(X)

    return bce + beta * kl, bce, kl


def vae_eval_loop(model, dataloader: DataLoader, loss_fn):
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




def vae_train_loop(model, dataloader, loss_fn, optimizer):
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
