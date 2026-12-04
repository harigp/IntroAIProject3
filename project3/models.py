"""PyTorch models (neural networks only, as the project rules allow).

MLPRegressor: 13 standardised features -> 64 -> 32 -> 16 -> 1 (ReLU).
GridCNN:      3 x 41 x 41 grid -> three conv blocks -> 64 -> 1.

train_regressor() is a plain mini-batch Adam loop (output bias starts at the
training mean) with early stopping on the
validation MSE: it keeps the weights of the best validation epoch and stops
after `patience` epochs without improvement.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


class MLPRegressor(nn.Module):
    def __init__(self, d_in: int, hidden=(64, 32, 16)):
        super().__init__()
        layers, prev = [], d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)


class GridCNN(nn.Module):
    def __init__(self, channels: int = 3):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(channels, 16), block(16, 32), block(32, 32))  # 41->20->10->5
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * 5 * 5, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def predict(model: nn.Module, X: np.ndarray, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.as_tensor(X[i:i + batch], dtype=torch.float32)).numpy())
    return np.concatenate(out).astype(np.float64)


def train_regressor(model: nn.Module, Xtr, ytr, Xva, yva, *, y_scale: float, lr: float = 1e-3,
                    batch: int = 512, max_epochs: int = 60, patience: int = 8, seed: int = 0,
                    weight_decay: float = 0.0, log=None):
    """Mini-batch Adam on MSE of y / y_scale. Returns the history dict."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    # Start the output at the training mean (like the linear model's bias), so
    # early epochs learn the variation instead of the overall level.
    last = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
    with torch.no_grad():
        last.bias.fill_(float(np.mean(ytr)) / y_scale)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    yt = torch.as_tensor(ytr / y_scale, dtype=torch.float32)
    hist = {"train_mse": [], "val_mse": []}
    best, best_state, bad = np.inf, None, 0
    for epoch in range(max_epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(yt), generator=g).split(batch):
            xb = torch.as_tensor(Xtr[idx.numpy()], dtype=torch.float32)
            loss = nn.functional.mse_loss(model(xb), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        hist["train_mse"].append(total / len(yt) * y_scale ** 2)
        val = float(((predict(model, Xva) * y_scale - yva) ** 2).mean())
        hist["val_mse"].append(val)
        if log:
            log(f"  epoch {epoch + 1:3d}  train MSE {hist['train_mse'][-1]:10.1f}  val MSE {val:10.1f}")
        if val < best - 1e-6:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    hist["best_epoch"] = int(np.argmin(hist["val_mse"]) + 1)
    return hist
