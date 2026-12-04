"""Federated learning simulation in plain PyTorch (FedAvg and FedProx).

Every client trains on its own data, only model weights travel. The loop is written
by hand so each step is easy to read and to measure (accuracy, bytes sent, time).
The same model and training code also run in a real Flower deployment (flower_app.py).
"""
import time

import numpy as np
import torch

from .config import FEDPROX_MU, LOCAL_EPOCHS, ROUNDS
from .model import IDSNet, count_params, get_weights, set_weights
from .train import evaluate, make_loader, train_local


def weighted_average(weight_lists, sizes):
    total = float(sum(sizes))
    return [
        sum(w[i] * (n / total) for w, n in zip(weight_lists, sizes))
        for i in range(len(weight_lists[0]))
    ]


def coordinate_median(weight_lists):
    """Robust aggregation: for every weight, keep the median value over the clients.
    A few malicious clients cannot pull the median far, unlike the mean."""
    return [torch.stack([w[i] for w in weight_lists]).median(dim=0).values
            for i in range(len(weight_lists[0]))]


def run_federated(clients, X_test, y_test, algo="fedavg", rounds=ROUNDS, local_epochs=LOCAL_EPOCHS,
                  mu=FEDPROX_MU, update_dtype=torch.float32, seed=42, model_fn=IDSNet,
                  init_weights=None, masks=None, verbose=True,
                  clients_per_round=None, aggregator="mean", attackers=(), attack=None):
    """clients: list of (X_train, y_train). Returns (global_model, history).

    clients_per_round: if set, only this many clients (picked at random) train each round.
    aggregator: "mean" (FedAvg weighted average) or "median" (coordinate-wise median).
    attackers / attack: ids of malicious clients and their attack. "sign_flip" sends the
    opposite of the honest update, 3 times larger (model poisoning). Label flipping is done
    on the data before calling this function.
    """
    torch.manual_seed(seed)
    global_model = model_fn()
    if init_weights is not None:
        set_weights(global_model, init_weights)
    n_params = count_params(global_model)
    bytes_per_value_up = torch.tensor([], dtype=update_dtype).element_size()
    prox = mu if algo == "fedprox" else 0.0
    history, comm_bytes = [], 0
    t0 = time.perf_counter()
    pick = np.random.default_rng(seed)

    for rnd in range(1, rounds + 1):
        gw = get_weights(global_model)
        updates, sizes = [], []
        if clients_per_round:
            chosen = sorted(pick.choice(len(clients), clients_per_round, replace=False).tolist())
        else:
            chosen = list(range(len(clients)))
        for cid in chosen:
            Xc, yc = clients[cid]
            local = model_fn()
            set_weights(local, gw)
            loader = make_loader(Xc, yc, seed=seed * 1000 + rnd * 10 + cid)
            train_local(local, loader, epochs=local_epochs, prox_mu=prox,
                        global_weights=[p.detach() for p in local.parameters()] if prox else None)
            w = get_weights(local)
            if cid in attackers and attack == "sign_flip":
                w = [g - 3.0 * (wi - g) for wi, g in zip(w, gw)]
            if masks is not None:  # keep pruned weights at zero
                w = [wi * m for wi, m in zip(w, masks)]
            # simulate the upload in a lower precision (e.g. float16) to cut traffic
            w = [wi.to(update_dtype).to(torch.float32) for wi in w]
            updates.append(w)
            sizes.append(len(yc))
        agg = coordinate_median(updates) if aggregator == "median" else weighted_average(updates, sizes)
        set_weights(global_model, agg)
        # download (float32) + upload (update_dtype) for every client taking part this round
        comm_bytes += len(chosen) * n_params * (4 + bytes_per_value_up)
        m = evaluate(global_model, X_test, y_test)
        m.update(round=rnd, comm_mb=comm_bytes / 1e6, time_s=time.perf_counter() - t0)
        history.append(m)
        if verbose and (rnd % 5 == 0 or rnd == 1):
            print(f"  [{algo}] round {rnd:2d}  acc={m['accuracy']:.4f}  macroF1={m['macro_f1']:.4f}  "
                  f"comm={m['comm_mb']:.2f} MB", flush=True)
    return global_model, history


def run_local_only(clients, X_test, y_test, epochs=ROUNDS * LOCAL_EPOCHS, seed=42, model_fn=IDSNet):
    """Baseline without collaboration: each device trains alone on its own traffic."""
    out = []
    for cid, (Xc, yc) in enumerate(clients):
        torch.manual_seed(seed + cid)
        m = model_fn()
        train_local(m, make_loader(Xc, yc, seed=seed + cid), epochs=epochs)
        r = evaluate(m, X_test, y_test)
        r["client"] = cid
        out.append(r)
    return out


def run_centralized(X_train, y_train, X_test, y_test, epochs=ROUNDS * LOCAL_EPOCHS, seed=42, model_fn=IDSNet):
    """Upper bound: all raw data pooled on one server (what FL avoids for privacy)."""
    torch.manual_seed(seed)
    m = model_fn()
    t0 = time.perf_counter()
    train_local(m, make_loader(X_train, y_train, seed=seed), epochs=epochs)
    r = evaluate(m, X_test, y_test)
    r["time_s"] = time.perf_counter() - t0
    return m, r


def iid_split(clients, seed=42):
    """Same data, but shuffled evenly across clients (the easy IID case, for comparison)."""
    X = np.concatenate([c[0] for c in clients])
    y = np.concatenate([c[1] for c in clients])
    idx = np.random.default_rng(seed).permutation(len(y))
    parts = np.array_split(idx, len(clients))
    return [(X[p], y[p]) for p in parts]
