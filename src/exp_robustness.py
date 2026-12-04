"""Extra experiments: client selection and poisoning attacks on federated learning.

1. Client selection: only 5 of the 9 devices train in each round (picked at random).
2. Poisoning: 2 of the 9 devices are malicious.
   * label flipping: they label all their attack traffic as benign, to teach the shared
     model to let attacks through;
   * sign flipping: they send the opposite of an honest update, 3 times larger.
   Each attack is run with FedAvg (mean) and with a robust aggregation (coordinate median).

Results are saved to results/part4_robustness.json.

Usage (from the project root):  python -m src.exp_robustness
"""
import functools
import json

from .config import CLASS_TO_ID, DEVICES, RESULTS_DIR, ROUNDS, SEED
from .data import prepare
from .federated import run_federated

print = functools.partial(print, flush=True)
ATTACKERS = (0, 1)  # Danmini doorbell and Ecobee thermostat (both hold all 11 classes)


def label_flipped(clients):
    out = []
    for cid, (X, y) in enumerate(clients):
        if cid in ATTACKERS:
            y = y.copy()
            y[:] = CLASS_TO_ID["benign"]
        out.append((X, y))
    return out


def main():
    clients, _, X_test, y_test = prepare()
    runs = {
        "clean_mean": dict(clients=clients),
        "select_5_of_9": dict(clients=clients, clients_per_round=5),
        "clean_median": dict(clients=clients, aggregator="median"),
        "labelflip_mean": dict(clients=label_flipped(clients)),
        "labelflip_median": dict(clients=label_flipped(clients), aggregator="median"),
        "signflip_mean": dict(clients=clients, attackers=ATTACKERS, attack="sign_flip"),
        "signflip_median": dict(clients=clients, attackers=ATTACKERS, attack="sign_flip", aggregator="median"),
    }
    res = {"attackers": [DEVICES[i] for i in ATTACKERS], "rounds": ROUNDS}
    for name, kw in runs.items():
        print(f" {name}")
        _, hist = run_federated(X_test=X_test, y_test=y_test, algo="fedavg", rounds=ROUNDS, seed=SEED, **kw)
        res[name] = {"final": hist[-1], "history": hist}
        f = hist[-1]
        print(f"   final macroF1={f['macro_f1']:.4f} detection={f['detection_rate']:.4f} "
              f"false_alarms={f['false_alarm_rate']:.4f} comm={f['comm_mb']:.1f} MB")
        with open(RESULTS_DIR / "part4_robustness.json", "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
