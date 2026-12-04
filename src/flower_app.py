"""Real Flower deployment: one server and 9 clients (one per IoT device) talking over gRPC.

The simulation in federated.py is used for the experiments. This file shows that the
same model and training code run as a real distributed system with Flower.

Usage (from the project root):
    python -m src.flower_app demo --rounds 5          # 1 server process + 1 process with the 9 clients
    python -m src.flower_app server --rounds 5        # or start them by hand:
    python -m src.flower_app clients                  #   the 9 clients in one process (one thread each)
    python -m src.flower_app client --cid 0           #   or one process per device (needs ~0.6 GB each)
"""
import argparse
import subprocess
import sys
import threading
import time
import warnings

import numpy as np
import torch

from .config import DEVICES, FEDPROX_MU, LOCAL_EPOCHS, SEED
from .data import prepare_device, prepare_test
from .model import IDSNet, get_weights, set_weights
from .train import evaluate, make_loader, train_local

warnings.filterwarnings("ignore", category=DeprecationWarning)
ADDRESS = "127.0.0.1:8085"


def to_numpy(weights):
    return [w.numpy() for w in weights]


def to_torch(arrays):
    return [torch.from_numpy(np.asarray(a)) for a in arrays]


def make_client(cid: int):
    import flwr as fl

    (Xtr, ytr), (Xte, yte) = prepare_device(cid)  # this device's own data only
    model = IDSNet()

    class IoTClient(fl.client.NumPyClient):
        def get_parameters(self, config):
            return to_numpy(get_weights(model))

        def fit(self, parameters, config):
            set_weights(model, to_torch(parameters))
            mu = float(config.get("proximal_mu", 0.0))
            train_local(model, make_loader(Xtr, ytr, seed=SEED + cid), epochs=LOCAL_EPOCHS,
                        prox_mu=mu, global_weights=[p.detach() for p in model.parameters()] if mu else None)
            return to_numpy(get_weights(model)), len(ytr), {}

        def evaluate(self, parameters, config):
            set_weights(model, to_torch(parameters))
            m = evaluate(model, Xte, yte)
            return 1.0 - m["accuracy"], len(yte), {"macro_f1": m["macro_f1"]}

    print(f"client {cid} ({DEVICES[cid]}): {len(ytr)} training rows", flush=True)
    return IoTClient().to_client()


def run_client(cid: int):
    """One device = one process (to run on separate machines, or on a PC with enough RAM)."""
    import flwr as fl

    fl.client.start_client(server_address=ADDRESS, client=make_client(cid))


def run_all_clients():
    """All 9 devices in one process, one thread each. Every client keeps its own data and
    its own gRPC connection to the server; only the Python process is shared, because each
    PyTorch process reserves about 0.6 GB of memory."""
    import flwr as fl

    clients = [make_client(cid) for cid in range(len(DEVICES))]
    threads = [threading.Thread(target=fl.client.start_client,
                                kwargs=dict(server_address=ADDRESS, client=c)) for c in clients]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def run_server(rounds: int):
    import flwr as fl

    X_test, y_test = prepare_test()  # pooled test set, for central evaluation only
    model = IDSNet()

    def central_eval(server_round, parameters, config):
        set_weights(model, to_torch(parameters))
        m = evaluate(model, X_test, y_test)
        print(f"[server] round {server_round}: acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f}", flush=True)
        return 1.0 - m["accuracy"], m

    n = len(DEVICES)
    strategy = fl.server.strategy.FedProx(
        proximal_mu=FEDPROX_MU, fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=n, min_evaluate_clients=n, min_available_clients=n,
        evaluate_fn=central_eval,
        initial_parameters=fl.common.ndarrays_to_parameters(to_numpy(get_weights(model))),
    )
    fl.server.start_server(server_address=ADDRESS, config=fl.server.ServerConfig(num_rounds=rounds), strategy=strategy)


def demo(rounds: int):
    exe = sys.executable
    server = subprocess.Popen([exe, "-m", "src.flower_app", "server", "--rounds", str(rounds)])
    time.sleep(8)
    clients = subprocess.Popen([exe, "-m", "src.flower_app", "clients"])
    server.wait()
    clients.wait(timeout=120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["server", "client", "clients", "demo"])
    ap.add_argument("--cid", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)  # many clients share the CPU
    {"server": lambda: run_server(a.rounds), "client": lambda: run_client(a.cid),
     "clients": run_all_clients, "demo": lambda: demo(a.rounds)}[a.role]()
