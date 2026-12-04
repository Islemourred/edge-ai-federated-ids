"""Load the processed N-BaIoT data, one client per IoT device.

Feature scaling is computed in a federated way: each client shares only counts,
sums and sums of squares of its training features, never raw rows.
"""
import numpy as np

from .config import DEVICES, PROC_DIR


def load_clients(devices=DEVICES):
    clients, tests = [], []
    for d in devices:
        z = np.load(PROC_DIR / f"{d}.npz")
        clients.append((z["X_train"].astype(np.float64), z["y_train"].astype(np.int64)))
        tests.append((z["X_test"].astype(np.float64), z["y_test"].astype(np.int64)))
    return clients, tests


def federated_scaler(clients):
    """Global mean and std built from per-client sufficient statistics."""
    n = sum(len(X) for X, _ in clients)
    s1 = sum(X.sum(0) for X, _ in clients)
    s2 = sum((X ** 2).sum(0) for X, _ in clients)
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
    return mean, std


def prepare(devices=DEVICES):
    """Returns scaled float32 client train sets, per-client test sets and the pooled test set."""
    clients, tests = load_clients(devices)
    # log1p tames the very large ranges of N-BaIoT traffic statistics
    clients = [(np.sign(X) * np.log1p(np.abs(X)), y) for X, y in clients]
    tests = [(np.sign(X) * np.log1p(np.abs(X)), y) for X, y in tests]
    mean, std = federated_scaler(clients)

    def scale(X):
        return ((X - mean) / std).astype(np.float32)

    clients = [(scale(X), y) for X, y in clients]
    tests = [(scale(X), y) for X, y in tests]
    X_test = np.concatenate([t[0] for t in tests])
    y_test = np.concatenate([t[1] for t in tests])
    return clients, tests, X_test, y_test
