"""Training and evaluation helpers shared by every experiment."""
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import BATCH_SIZE, CLASS_TO_ID, LR

BENIGN = CLASS_TO_ID["benign"]


def make_loader(X, y, shuffle=True, batch_size=BATCH_SIZE, seed=0):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g)


def train_local(model, loader, epochs=1, lr=LR, prox_mu=0.0, global_weights=None):
    """Local training. With prox_mu > 0 this is FedProx: a penalty keeps the local
    model close to the global one, which helps when client data are very different."""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    if prox_mu > 0:
        anchor = [w.detach().clone() for w in global_weights]
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            if prox_mu > 0:
                prox = sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
                loss = loss + 0.5 * prox_mu * prox
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model, X, batch_size=4096):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        out.append(model(torch.from_numpy(X[i:i + batch_size])).argmax(1).numpy())
    return np.concatenate(out)


def metrics(y_true, y_pred):
    """Research metrics plus the IDS metrics that operators care about."""
    benign = y_true == BENIGN
    attack = ~benign
    pred_attack = y_pred != BENIGN
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        # share of normal traffic wrongly raised as an alarm
        "false_alarm_rate": float(pred_attack[benign].mean()) if benign.any() else float("nan"),
        # share of attacks detected as an attack (any attack type)
        "detection_rate": float(pred_attack[attack].mean()) if attack.any() else float("nan"),
    }


def evaluate(model, X, y):
    return metrics(y, predict(model, X))
