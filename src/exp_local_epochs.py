"""Extra experiment: more local work per round (E = 3) vs E = 1, same 30 rounds.

More local epochs means more computation on each device but the same number of
communication rounds, so accuracy per megabyte sent goes up. Results are added to
results/part1_federated.json under "fedavg_noniid_E3".

Usage (from the project root):  python -m src.exp_local_epochs
"""
import json

from .config import RESULTS_DIR, ROUNDS, SEED
from .data import prepare
from .federated import run_federated


def main():
    clients, _, X_test, y_test = prepare()
    _, hist = run_federated(clients, X_test, y_test, algo="fedavg", rounds=ROUNDS, local_epochs=3, seed=SEED)
    path = RESULTS_DIR / "part1_federated.json"
    res = json.load(open(path, encoding="utf-8"))
    res["fedavg_noniid_E3"] = {"final": hist[-1], "history": hist}
    json.dump(res, open(path, "w", encoding="utf-8"), indent=2)
    print("final:", hist[-1])


if __name__ == "__main__":
    main()
