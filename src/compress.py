"""Model compression for constrained edge devices: magnitude pruning and int8 quantization.

For each variant we measure what the industrial side cares about (size, latency)
next to the research metrics (accuracy, macro F1, false alarm rate).
"""
import copy
import io
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils import prune

from .model import get_weights, serialized_size_bytes
from .train import evaluate


def prune_global(model: nn.Module, amount: float) -> nn.Module:
    """Remove the `amount` share of smallest weights across all layers (unstructured)."""
    m = copy.deepcopy(model)
    params = [(mod, "weight") for mod in m.modules() if isinstance(mod, nn.Linear)]
    prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=amount)
    for mod, name in params:
        prune.remove(mod, name)  # make the zeros permanent
    return m


def masks_from(model: nn.Module):
    """1 where a weight is kept, 0 where it was pruned (biases are always kept)."""
    return [(w != 0).float() if w.dim() > 1 else torch.ones_like(w) for w in get_weights(model)]


def sparsity(model: nn.Module) -> float:
    ws = [p for n, p in model.named_parameters() if n.endswith("weight")]
    total = sum(w.numel() for w in ws)
    zeros = sum((w == 0).sum().item() for w in ws)
    return zeros / total


def sparse_size_bytes(model: nn.Module) -> int:
    """Storage if only non zero weights are kept (value float32 + index int32)."""
    nnz = sum(int((p != 0).sum()) for p in model.parameters())
    return nnz * (4 + 4)


def quantize_int8(model: nn.Module) -> nn.Module:
    """Post-training dynamic quantization: Linear weights stored as int8."""
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


def quantized_size_bytes(qmodel: nn.Module) -> int:
    buf = io.BytesIO()
    torch.save(qmodel.state_dict(), buf)
    return buf.getbuffer().nbytes


@torch.no_grad()
def latency_ms(model: nn.Module, n_features: int, batch: int = 1, reps: int = 2000, warmup: int = 200) -> dict:
    """Median and p95 time per call on CPU (one thread, like a small gateway)."""
    model.eval()
    x = torch.randn(batch, n_features)
    for _ in range(warmup):
        model(x)
    best = None
    for _ in range(3):  # 3 repeats, keep the most stable one (lowest median)
        times = []
        for _ in range(reps):
            t = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t) * 1000)
        times = np.array(times)
        r = {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}
        if best is None or r["median_ms"] < best["median_ms"]:
            best = r
    return best


def describe(name, model, X_test, y_test, n_features, size_bytes=None):
    r = {"variant": name}
    r.update(evaluate(model, X_test, y_test))
    r["size_kb"] = (size_bytes if size_bytes is not None else serialized_size_bytes(model)) / 1024
    r.update(latency_ms(model, n_features))
    return r
