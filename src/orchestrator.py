"""Resource orchestration of several AI applications sharing one constrained edge device.

Step 1 (profiling): every model variant is really executed on the CPU with a single
thread, and its inference time is measured.
Step 2 (simulation): a discrete-event simulator replays Poisson request streams of three
concurrent applications on one core, using the measured service times, and compares
scheduling policies. This is how one decides, before deployment, which policy keeps
the critical intrusion detector within its deadline when the device gets busy.
"""
import heapq
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from .compress import latency_ms


# ---------- the three concurrent applications ----------

class AnomalyAE(nn.Module):
    """Sensor anomaly detector (autoencoder over 115 features)."""

    def __init__(self, d=115):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU(),
                                 nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, d))

    def forward(self, x):
        return self.net(x)


class InspectCNN(nn.Module):
    """Visual quality inspection workload (small CNN on grayscale images)."""

    def __init__(self, n_classes=2):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.h = nn.Linear(64, n_classes)

    def forward(self, x):
        return self.h(self.f(x).flatten(1))


@torch.no_grad()
def cnn_latency(model, side, reps=300, warmup=30):
    model.eval()
    x = torch.randn(1, 1, side, side)
    for _ in range(warmup):
        model(x)
    import time
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        model(x)
        ts.append((time.perf_counter() - t) * 1000)
    return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}


# ---------- simulation ----------

@dataclass(order=True)
class Job:
    sort_key: tuple
    app: str = field(compare=False)
    arrival: float = field(compare=False)
    deadline: float = field(compare=False)


def simulate(apps, policy, horizon_ms=60_000, seed=0, adaptive=False, backlog_threshold=3):
    """apps: dict name -> {rate_per_s, deadline_ms, priority, weight, variants: [(name, mean_ms, quality)]}.
    The first variant is the full-quality model. Under load, the adaptive mode picks the
    variant with the lowest measured latency.
    policy: 'fifo' | 'priority' | 'edf'. adaptive=True switches an app to its cheapest
    variant when the queue is long (model selection under load)."""
    rng = np.random.default_rng(seed)
    arrivals = []
    for name, a in apps.items():
        t = 0.0
        while True:
            t += rng.exponential(1000.0 / a["rate_per_s"])
            if t > horizon_ms:
                break
            arrivals.append((t, name))
    arrivals.sort()

    def key(job_app, arr, dl, seq):
        if policy == "fifo":
            return (arr, seq)
        if policy == "priority":
            return (apps[job_app]["priority"], arr, seq)
        return (dl, seq)  # edf

    queue, now, i, seq = [], 0.0, 0, 0
    stats = {n: {"n": 0, "met": 0, "lat": [], "quality": []} for n in apps}
    busy = 0.0
    while i < len(arrivals) or queue:
        if not queue:
            now = max(now, arrivals[i][0])
        while i < len(arrivals) and arrivals[i][0] <= now:
            t, n = arrivals[i]
            dl = t + apps[n]["deadline_ms"]
            heapq.heappush(queue, Job(key(n, t, dl, seq), n, t, dl))
            seq += 1
            i += 1
        job = heapq.heappop(queue)
        a = apps[job.app]
        if adaptive and len(queue) >= backlog_threshold:
            variant = min(a["variants"], key=lambda v: v[1])  # fastest measured variant
        else:
            variant = a["variants"][0]  # full-quality model
        _, mean_ms, quality = variant
        service = rng.gamma(16.0, mean_ms / 16.0)  # measured mean, small jitter
        now += service
        busy += service
        s = stats[job.app]
        s["n"] += 1
        lat = now - job.arrival
        s["lat"].append(lat)
        on_time = now <= job.deadline
        s["met"] += on_time
        s["quality"].append(quality if on_time else 0.0)

    out = {"cpu_utilization": busy / max(now, 1e-9)}
    utility, wsum = 0.0, 0.0
    for n, s in stats.items():
        lat = np.array(s["lat"]) if s["lat"] else np.array([0.0])
        miss = 1 - s["met"] / max(s["n"], 1)
        q = float(np.mean(s["quality"])) if s["quality"] else 0.0
        out[n] = {"requests": s["n"], "deadline_miss_rate": miss,
                  "p95_latency_ms": float(np.percentile(lat, 95)), "delivered_quality": q}
        utility += apps[n]["weight"] * q
        wsum += apps[n]["weight"]
    out["utility"] = utility / wsum
    return out


def profile_variants(ids_fp32, ids_int8, n_features=115, seed=0):
    """Measure real single-thread CPU latency of each model variant."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    ae = AnomalyAE(n_features)
    ae_int8 = torch.ao.quantization.quantize_dynamic(ae, {nn.Linear}, dtype=torch.qint8)
    cnn = InspectCNN()
    prof = {
        "ids_fp32": latency_ms(ids_fp32, n_features)["median_ms"],
        "ids_int8": latency_ms(ids_int8, n_features)["median_ms"],
        "ae_fp32": latency_ms(ae, n_features)["median_ms"],
        "ae_int8": latency_ms(ae_int8, n_features)["median_ms"],
        "cnn_128": cnn_latency(cnn, 128)["median_ms"],
        "cnn_64": cnn_latency(cnn, 64)["median_ms"],
    }
    return prof
