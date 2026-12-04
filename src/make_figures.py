"""Draw all figures from the saved JSON results (no retraining needed).

Usage (from the project root):  python -m src.make_figures
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import FIG_DIR, RESULTS_DIR  # noqa: E402


def load(name):
    with open(RESULTS_DIR / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def fl_convergence(p1):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    runs = [("fedavg_iid", "FedAvg, IID (easy case)"), ("fedavg_noniid", "FedAvg, non-IID"),
            ("fedprox_noniid", "FedProx, non-IID"), ("fedprox_noniid_fp16", "FedProx, non-IID, fp16 updates"),
            ("fedavg_noniid_E3", "FedAvg, non-IID, 3 local epochs")]
    for key, lab in runs:
        if key in p1:
            h = p1[key]["history"]
            ax.plot([x["round"] for x in h], [x["macro_f1"] for x in h], label=lab)
    ax.axhline(p1["centralized"]["macro_f1"], ls="--", c="k", lw=1, label="Centralized (all raw data, no privacy)")
    ax.axhline(p1["local_only"]["mean"]["macro_f1"], ls=":", c="r", lw=1, label="Local only, each device alone (mean)")
    ax.set_xlabel("Federated round"); ax.set_ylabel("Macro F1, 11 classes (global test)")
    ax.set_title("Federated intrusion detection on 9 real IoT devices (N-BaIoT)")
    ax.legend(fontsize=7.5, loc="lower right"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fl_convergence.png", dpi=150); plt.close(fig)


def compression(p2):
    rows = p2["rows"]
    names = [r["variant"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    y = range(len(rows))
    for ax, key, title, fmt in [(axes[0], "macro_f1", "Macro F1 (higher is better)", "{:.3f}"),
                                (axes[1], "size_kb", "Model size, KB (lower is better)", "{:.1f}"),
                                (axes[2], "median_ms", "Latency per flow, ms, 1 CPU thread", "{:.4f}")]:
        vals = [r[key] for r in rows]
        ax.barh(list(y), vals, color=["#2b6cb0" if "ONNX" not in n else "#2f855a" for n in names])
        for i, v in enumerate(vals):
            ax.text(v, i, " " + fmt.format(v), va="center", fontsize=7)
        ax.set_title(title, fontsize=9); ax.grid(axis="x", alpha=.3)
        ax.set_xlim(0, max(vals) * 1.3)
    axes[0].set_yticks(list(y)); axes[0].set_yticklabels(names, fontsize=8); axes[0].invert_yaxis()
    fig.suptitle("Compressing the federated IDS model for edge gateways (green: ONNX Runtime)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG_DIR / "compression_tradeoff.png", dpi=150); plt.close(fig)


def orchestration(p3):
    sweep = p3["sweep"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    labels = list(dict.fromkeys(s["policy"] for s in sweep))
    for lab in labels:
        pts = [s for s in sweep if s["policy"] == lab]
        x = [p["load"] for p in pts]
        axes[0].plot(x, [p["ids"]["deadline_miss_rate"] for p in pts], marker="o", label=lab)
        axes[1].plot(x, [p["inspection"]["deadline_miss_rate"] for p in pts], marker="o", label=lab)
        axes[2].plot(x, [p["utility"] for p in pts], marker="o", label=lab)
    for a, t in zip(axes, ["Intrusion detector: deadline miss rate", "Visual inspection: deadline miss rate",
                           "Overall weighted utility"]):
        a.set_title(t, fontsize=9); a.set_xlabel("Device load (CPU demand of full models / capacity)"); a.grid(alpha=.3)
        a.axvline(1.0, c="grey", lw=.8, ls="--")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG_DIR / "orchestration.png", dpi=150); plt.close(fig)


def robustness(p4):
    labels = [("clean_mean", "No attack, FedAvg"), ("clean_median", "No attack, median"),
              ("labelflip_mean", "Label flipping, FedAvg"), ("labelflip_median", "Label flipping, median"),
              ("signflip_mean", "Sign flipping, FedAvg"), ("signflip_median", "Sign flipping, median")]
    labels = [(k, n) for k, n in labels if k in p4]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    y = range(len(labels))
    for ax, key, title, scale, fmt in [(axes[0], "macro_f1", "Macro F1, 11 classes (higher is better)", 1, " {:.3f}"),
                                       (axes[1], "false_alarm_rate", "False alarm rate, % (lower is better)", 100, " {:.2f}%")]:
        vals = [p4[k]["final"][key] * scale for k, _ in labels]
        ax.barh(list(y), vals, color=["#2f855a" if "median" in k else "#2b6cb0" for k, _ in labels])
        for i, v in enumerate(vals):
            ax.text(v, i, fmt.format(v), va="center", fontsize=7)
        ax.set_xlim(0, max(vals) * 1.2); ax.set_title(title, fontsize=9); ax.grid(axis="x", alpha=.3)
    axes[0].set_yticks(list(y)); axes[0].set_yticklabels([n for _, n in labels], fontsize=8); axes[0].invert_yaxis()
    axes[1].set_yticks(list(y)); axes[1].set_yticklabels([]); axes[1].invert_yaxis()
    fig.suptitle("2 malicious devices out of 9 (green: robust median aggregation)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG_DIR / "robustness.png", dpi=150); plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fl_convergence(load("part1_federated"))
    compression(load("part2_compression"))
    orchestration(load("part3_orchestration"))
    if (RESULTS_DIR / "part4_robustness.json").exists():
        robustness(load("part4_robustness"))
    print("figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
