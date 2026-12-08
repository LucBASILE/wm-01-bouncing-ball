import torch

from torch.nn import functional as F

DEVICE = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

def ae_loss(x_hat, X):
    return F.binary_cross_entropy(x_hat, X, reduction="sum") / len(X)


def ae_eval_loop(model, dataloader, loss_fn):
    total_loss = 0

    model.eval()
    with torch.no_grad():
        for X, _ in dataloader:
            X = X.to(DEVICE)

            x_hat, _ = model(X)
            loss = loss_fn(x_hat, X)
            
            total_loss += loss.item()
    
    return {"loss": total_loss / len(dataloader)}



def ae_train_loop(model, dataloader, loss_fn, optimizer):
    size = len(dataloader.dataset)

    model.train()
    total_loss = 0
    for batch, (X, _) in enumerate(dataloader):
        X = X.to(DEVICE)

        x_hat, _ = model(X)
        loss = loss_fn(x_hat, X)

        total_loss += loss.item()

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss_value, current = loss.item(), batch * dataloader.batch_size + len(X)
            print(f"loss: {loss_value:>7f}  [{current:>5d}/{size:>5d}]")

    return {"loss": total_loss / len(dataloader)}


if __name__ == "__main__":
    print()