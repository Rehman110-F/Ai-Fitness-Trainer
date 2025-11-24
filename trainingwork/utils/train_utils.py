import torch
import torch.nn.functional as F

def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0

    for X, Y_target in dataloader:
        X, Y_target = X.to(device), Y_target.to(device)

        optimizer.zero_grad()

        pred = model(X)          # regression output
        loss = F.mse_loss(pred, Y_target)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)   # <-- returns a float
    


def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for X, Y_target in dataloader:
            X, Y_target = X.to(device), Y_target.to(device)

            pred = model(X)
            loss = F.mse_loss(pred, Y_target)

            total_loss += loss.item()

    return total_loss / len(dataloader)   # <-- returns a float
