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


def _log(X):
    # log1p tames the very large ranges of N-BaIoT traffic statistics
    return np.sign(X) * np.log1p(np.abs(X))


def _load_one(device, split):
    z = np.load(PROC_DIR / f"{device}.npz")
    return _log(z[f"X_{split}"].astype(np.float64)), z[f"y_{split}"].astype(np.int64)


def shared_scaler(devices=DEVICES):
    """Same scaler as prepare(), but built one device at a time to save memory.

    Only the sufficient statistics (count, sum, sum of squares) of each device are kept,
    which is exactly what each client would send to the server in a real deployment.
    """
    n, s1, s2 = 0, 0.0, 0.0
    for d in devices:
        X, _ = _load_one(d, "train")
        n += len(X); s1 = s1 + X.sum(0); s2 = s2 + (X ** 2).sum(0)
        del X
    mean = s1 / n
    return mean, np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))


def prepare_device(cid, devices=DEVICES):
    """Scaled train and test data of one device only (used by a Flower client process)."""
    mean, std = shared_scaler(devices)
    (Xtr, ytr), (Xte, yte) = _load_one(devices[cid], "train"), _load_one(devices[cid], "test")
    return (((Xtr - mean) / std).astype(np.float32), ytr), (((Xte - mean) / std).astype(np.float32), yte)


def prepare_test(devices=DEVICES):
    """Scaled pooled test set only (used by the Flower server for central evaluation)."""
    mean, std = shared_scaler(devices)
    parts = [_load_one(d, "test") for d in devices]
    X = np.concatenate([((X - mean) / std).astype(np.float32) for X, _ in parts])
    return X, np.concatenate([y for _, y in parts])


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
