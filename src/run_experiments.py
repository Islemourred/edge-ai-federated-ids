"""Run every experiment of the project and save results (JSON) and figures (PNG).

Usage (from the project root):  python -m src.run_experiments [--quick]
"""
import argparse
import functools
import json
import time

import numpy as np
import torch

from . import compress as C
from .config import CLASSES, DEVICES, MODELS_DIR, RESULTS_DIR, ROUNDS, SEED
from .data import prepare
from .federated import iid_split, run_centralized, run_federated, run_local_only
from .model import count_params, get_weights, serialized_size_bytes
from .orchestrator import profile_variants, simulate

print = functools.partial(print, flush=True)  # show progress live, even when piped to a file


def save(name, obj):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def part1_federated(clients, tests, X_test, y_test, rounds):
    print("\n=== Part 1: federated intrusion detection ===")
    res = {}
    _, res["centralized"] = run_centralized(np.concatenate([c[0] for c in clients]),
                                            np.concatenate([c[1] for c in clients]), X_test, y_test,
                                            epochs=rounds, seed=SEED)
    print("  centralized:", {k: round(v, 4) for k, v in res["centralized"].items()})
    local = run_local_only(clients, X_test, y_test, epochs=rounds, seed=SEED)
    res["local_only"] = {"per_client": local,
                         "mean": {k: float(np.mean([r[k] for r in local]))
                                  for k in ("accuracy", "macro_f1", "false_alarm_rate", "detection_rate")}}
    print("  local-only mean:", {k: round(v, 4) for k, v in res["local_only"]["mean"].items()})

    runs = {
        "fedavg_noniid": dict(clients=clients, algo="fedavg"),
        "fedprox_noniid": dict(clients=clients, algo="fedprox"),
        "fedavg_iid": dict(clients=iid_split(clients, SEED), algo="fedavg"),
        "fedprox_noniid_fp16": dict(clients=clients, algo="fedprox", update_dtype=torch.float16),
    }
    models = {}
    for name, kw in runs.items():
        print(f" {name}")
        m, hist = run_federated(X_test=X_test, y_test=y_test, rounds=rounds, seed=SEED, **kw)
        models[name] = m
        res[name] = {"final": hist[-1], "history": hist}

    # per device, same global test set: what each device gets alone vs with the shared FL model
    fl_global = res["fedprox_noniid"]["final"]["macro_f1"]
    per_dev = []
    for d, (Xc, yc), lr in zip(DEVICES, clients, local):
        per_dev.append({"device": d, "attack_classes_in_own_data": int(len(np.unique(yc))) - 1,
                        "local_only_macro_f1": lr["macro_f1"], "federated_macro_f1": fl_global})
    res["per_device"] = per_dev
    save("part1_federated", res)
    torch.save(models["fedprox_noniid"].state_dict(), MODELS_DIR / "fedprox_global.pt")
    return models["fedprox_noniid"], res


def part2_compression(model, clients, X_test, y_test, finetune_rounds):
    print("\n=== Part 2: compression for edge devices ===")
    torch.set_num_threads(1)
    nf = X_test.shape[1]
    rows = [C.describe("fp32 (baseline)", model, X_test, y_test, nf)]
    q = C.quantize_int8(model)
    rows.append(C.describe("int8 dynamic quantization", q, X_test, y_test, nf, C.quantized_size_bytes(q)))
    for amount in (0.5, 0.7, 0.9):
        p = C.prune_global(model, amount)
        rows.append(C.describe(f"pruned {int(amount*100)}% (no fine-tune)", p, X_test, y_test, nf, C.sparse_size_bytes(p)))
    # prune 90%, then recover accuracy with a few federated rounds that keep the mask
    p90 = C.prune_global(model, 0.9)
    masks = C.masks_from(p90)
    ft, _ = run_federated(clients, X_test, y_test, algo="fedprox", rounds=finetune_rounds,
                          init_weights=get_weights(p90), masks=masks, seed=SEED, verbose=False)
    rows.append(C.describe(f"pruned 90% + {finetune_rounds} FL fine-tune rounds", ft, X_test, y_test, nf, C.sparse_size_bytes(ft)))
    ftq = C.quantize_int8(ft)
    rows.append(C.describe("pruned 90% + fine-tune + int8", ftq, X_test, y_test, nf, C.quantized_size_bytes(ftq)))

    # ONNX Runtime, the usual engine on Raspberry Pi class devices
    try:
        import onnxruntime as ort
        path = MODELS_DIR / "fedprox_global.onnx"
        torch.onnx.export(model.eval(), torch.randn(1, nf), str(path), input_names=["x"], output_names=["y"],
                          dynamic_axes={"x": {0: "batch"}}, dynamo=False)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        x = np.random.randn(1, nf).astype(np.float32)
        from onnxruntime.quantization import QuantType, quantize_dynamic

        from .train import metrics
        qpath = MODELS_DIR / "fedprox_global_int8.onnx"
        quantize_dynamic(str(path), str(qpath), weight_type=QuantType.QInt8)
        for label, pth in (("fp32 ONNX Runtime", path), ("int8 ONNX Runtime", qpath)):
            sess = ort.InferenceSession(str(pth), so, providers=["CPUExecutionProvider"])
            for _ in range(200):
                sess.run(None, {"x": x})
            ts = []
            for _ in range(2000):
                t = time.perf_counter()
                sess.run(None, {"x": x})
                ts.append((time.perf_counter() - t) * 1000)
            pred = sess.run(None, {"x": X_test})[0].argmax(1)
            r = {"variant": label}
            r.update(metrics(y_test, pred))
            r.update(size_kb=pth.stat().st_size / 1024, median_ms=float(np.median(ts)), p95_ms=float(np.percentile(ts, 95)))
            rows.append(r)
    except Exception as e:  # keep the pipeline running if ONNX is unavailable
        print("  ONNX step skipped:", e)

    for r in rows:
        r["sparsity"] = None
    for r in rows:
        print(f"  {r['variant']:<38} macroF1={r['macro_f1']:.4f} size={r['size_kb']:.1f} KB "
              f"latency={r['median_ms']:.4f} ms")
    save("part2_compression", {"params": count_params(model), "fp32_bytes": serialized_size_bytes(model), "rows": rows})
    return rows, q


def part3_orchestration(model, qmodel, comp_rows):
    print("\n=== Part 3: orchestrating 3 AI apps on one CPU core ===")
    prof = profile_variants(model, qmodel)
    print("  measured latency (ms):", {k: round(v, 4) for k, v in prof.items()})
    f1 = {r["variant"]: r["macro_f1"] for r in comp_rows}

    def apps(load):
        # request rates are scaled so that `load` ~ share of CPU time needed by the full models
        base = {"ids": 200.0, "anomaly": 50.0, "inspection": 10.0}
        need = (base["ids"] * prof["ids_fp32"] + base["anomaly"] * prof["ae_fp32"]
                + base["inspection"] * prof["cnn_128"]) / 1000.0
        k = load / need
        return {
            "ids": {"rate_per_s": base["ids"] * k, "deadline_ms": 5.0, "priority": 0, "weight": 3,
                    "variants": [("fp32", prof["ids_fp32"], f1["fp32 (baseline)"]),
                                 ("int8", prof["ids_int8"], f1["int8 dynamic quantization"])]},
            "anomaly": {"rate_per_s": base["anomaly"] * k, "deadline_ms": 50.0, "priority": 1, "weight": 2,
                        "variants": [("fp32", prof["ae_fp32"], 1.0), ("int8", prof["ae_int8"], 1.0)]},
            # quality of the 64 px input is an assumption (0.9), documented in the README
            "inspection": {"rate_per_s": base["inspection"] * k, "deadline_ms": 200.0, "priority": 2, "weight": 1,
                           "variants": [("128px", prof["cnn_128"], 1.0), ("64px", prof["cnn_64"], 0.9)]},
        }

    policies = [("FIFO", "fifo", False), ("Static priority", "priority", False),
                ("EDF", "edf", False), ("EDF + adaptive model selection", "edf", True)]
    sweep = []
    for load in (0.5, 0.7, 0.9, 1.1, 1.3):
        for label, pol, adapt in policies:
            r = simulate(apps(load), pol, adaptive=adapt, seed=SEED)
            r.update(load=load, policy=label)
            sweep.append(r)
            print(f"  load={load:.1f} {label:<32} IDS miss={r['ids']['deadline_miss_rate']:.3f} "
                  f"inspection miss={r['inspection']['deadline_miss_rate']:.3f} utility={r['utility']:.3f}")
    save("part3_orchestration", {"profile_ms": prof, "sweep": sweep})
    return prof, sweep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="few rounds, for a fast smoke test")
    args = ap.parse_args()
    rounds = 3 if args.quick else ROUNDS
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    clients, tests, X_test, y_test = prepare()
    summary = {"devices": DEVICES, "classes": CLASSES,
               "train_rows_per_client": [int(len(c[1])) for c in clients],
               "classes_per_client": [int(len(np.unique(c[1]))) for c in clients],
               "test_rows": int(len(y_test))}
    save("data_summary", summary)
    print("train rows per client:", summary["train_rows_per_client"])
    print("classes per client:  ", summary["classes_per_client"])
    model, p1 = part1_federated(clients, tests, X_test, y_test, rounds)
    rows, q = part2_compression(model, clients, X_test, y_test, finetune_rounds=2 if args.quick else 5)
    part3_orchestration(model, q, rows)
    from .make_figures import main as make_figures
    make_figures()
    print("\nDone. Results in", RESULTS_DIR)


if __name__ == "__main__":
    main()
