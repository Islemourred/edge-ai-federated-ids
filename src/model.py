"""Small neural network for intrusion detection, sized for constrained IoT gateways."""
import io

import torch
from torch import nn

from .config import CLASSES, N_FEATURES


class IDSNet(nn.Module):
    """A 3 layer MLP: 115 traffic features -> 11 classes (about 12k parameters)."""

    def __init__(self, n_features: int = N_FEATURES, n_classes: int = len(CLASSES), hidden=(64, 32)):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(n_features, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def serialized_size_bytes(model: nn.Module) -> int:
    """Size of the saved weights, as they would be stored or sent over the network."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def get_weights(model: nn.Module):
    """Weights as a list in a fixed (sorted by name) order, so pruned and plain models match."""
    sd = model.state_dict()
    return [sd[k].detach().cpu().clone() for k in sorted(sd)]


def set_weights(model: nn.Module, weights):
    keys = sorted(model.state_dict())
    model.load_state_dict(dict(zip(keys, weights)), strict=True)
