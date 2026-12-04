# Federated intrusion detection on small IoT devices

This project looks at four simple questions about AI on small industrial devices:

1. Can 9 IoT devices train one intrusion detector together, without sharing their raw network traffic?
2. How small and fast can this model become, and what do we lose?
3. When the detector shares one CPU core with other AI apps, how do we keep it on time?
4. What happens if only some devices train each round, or if some devices are malicious?

Everything runs on a normal laptop CPU, without a GPU.

## Data

I use the [N-BaIoT dataset](https://archive.ics.uci.edu/dataset/442) (Meidan et al., 2018). It contains
network traffic from 9 real IoT devices (doorbells, a thermostat, a baby monitor and cameras) infected
by two botnets, Gafgyt and Mirai. Each device is one client in the federated training.

* 11 classes: normal traffic, 5 Gafgyt attacks and 5 Mirai attacks.
* 115 features for each flow.
* I keep up to 4,000 flows per class and per device: 356,000 flows in total (47 MB).
* The devices are very different. Two of them (Ennio doorbell and Samsung webcam) were never infected
  by Mirai, so they only know half of the attacks.
* Even the data scaling is federated: devices only share counts and sums, never their data.

## Model

A small neural network (MLP, 115 → 64 → 32 → 11) with 9,867 parameters. It weighs 41 KB.

## Results

All numbers come from the files in `results/` (seed 42, 30 rounds).

### 1. Federated learning

| Setting | Macro F1 | False alarms | Data sent |
|---|---|---|---|
| Each device alone (average of 9) | 0.670 | 8.16% | nothing |
| FedAvg on the real devices | 0.776 | 0.28% | 21.3 MB |
| FedProx on the real devices | 0.771 | 0.22% | 21.3 MB |
| FedProx, updates sent in float16 | 0.772 | 0.22% | 16.0 MB |
| FedAvg, 3 local epochs, stopped at round 10 | 0.776 | 0.39% | **7.1 MB** |
| FedAvg, data shuffled evenly (easy case) | 0.797 | 0.14% | 21.3 MB |
| All data on one server (no privacy) | 0.871 | 0.11% | all raw traffic |

![Federated convergence](results/figures/fl_convergence.png)

What I learned:

* **Working together helps the weakest devices the most.** Alone, the two devices that never saw Mirai
  only reach 0.33 and 0.32. With the shared model, every device reaches 0.77, and no raw traffic leaves
  any device. False alarms drop from 8.2% to about 0.2%.
* **Almost every attack is detected (99.98%).** The errors come from a few attack types that look very
  similar, like `gafgyt_tcp` and `gafgyt_udp`. The model sees the attack but sometimes gives it the
  wrong name.
* **FedProx is not better than FedAvg here.** The gap is small and I only used one seed.
* **Sending updates in float16 saves 25% of the traffic for free.**
* **With 3 local epochs, the model reaches the same score in 10 rounds instead of 30.** That is 3 times
  less traffic, but 3 times more work on each device.
* Different data on each device costs about 2 points (0.776 against 0.797 in the easy case).

### 2. Making the model smaller

Latency is the time to check one flow on one CPU thread.

| Version | Macro F1 | Size | Latency |
|---|---|---|---|
| Original (PyTorch, float32) | 0.771 | 41.2 KB | 0.030 ms |
| int8 (PyTorch) | 0.762 | 14.6 KB | 0.178 ms |
| 50% of the weights removed | 0.746 | 39.0 KB | 0.024 ms |
| 90% of the weights removed | 0.198 | 8.5 KB | 0.024 ms |
| 90% removed, then 5 federated rounds | 0.569 | 8.5 KB | 0.024 ms |
| ONNX Runtime, float32 | 0.771 | 39.3 KB | **0.008 ms** |
| **ONNX Runtime, int8** | **0.765** | **13.8 KB** | 0.011 ms |

![Compression](results/figures/compression_tradeoff.png)

What I learned:

* **int8 with ONNX Runtime is the best choice.** The model is 3 times smaller, loses only 0.6 point and
  is still faster than the original.
* **For such a small model, the engine matters more than the model.** ONNX Runtime runs the same model
  3.5 times faster than PyTorch. int8 in PyTorch is even slower here, because converting the data at
  run time costs more than it saves.
* **Removing weights (pruning) saves storage, not time.** This model is already very small, so removing
  90% of its weights breaks it. A few federated rounds bring part of the quality back.

### 3. Sharing one CPU core between three AI apps

| App | Requests | Deadline | Time per request (measured) |
|---|---|---|---|
| Intrusion detection (most important) | 200 per second | 5 ms | 0.020 ms |
| Sensor anomaly detection | 50 per second | 50 ms | 0.030 ms |
| Camera quality check | 10 per second | 200 ms | 3.75 ms (128 px) or 1.02 ms (64 px) |

How it works: I really run and time each model on the CPU. Then a simulator replays 60 seconds of
requests with these times. Load 1.0 means the core is exactly full, and load 1.3 means 30% more work
than the core can handle. Utility is a score between 0 and 1: the share of requests served on time,
weighted by how important each app is and by the quality of the model used.

| Policy | Detector late, load 0.9 | Detector late, load 1.3 | Camera late, load 1.3 | Utility, load 1.3 |
|---|---|---|---|---|
| First come, first served | 67.4% | 100% | 98.9% | 0.003 |
| Detector always first | 1.3% | 1.5% | 99.2% | 0.715 |
| Earliest deadline first (EDF) | 1.3% | 98.9% | 99.2% | 0.009 |
| **EDF + smaller model when busy** | **1.1%** | **1.3%** | **0.0%** | **0.874** |

![Orchestration](results/figures/orchestration.png)

What I learned:

* **First come, first served fails early.** The detector waits behind slow camera jobs and misses its
  deadline, even when the core is only half busy.
* **Putting the detector first protects it**, but the camera app stops working when the device is
  overloaded.
* **EDF works well until the core is full, then everything collapses.** This is the well known
  "domino effect": every job starts too late.
* **EDF that switches the camera to the 64 px model when the queue grows keeps all three apps on time
  more than 98.7% of the time, even at 130% load.** Choosing which model runs is as useful as choosing
  when it runs.

### 4. Client selection and malicious devices

Same setting as part 1 (FedAvg, 30 rounds). Two experiments:

* **Client selection:** only 5 of the 9 devices, picked at random, train in each round.
* **Poisoning:** 2 of the 9 devices (Danmini doorbell and Ecobee thermostat) are malicious.
  With *label flipping*, they label all their attack traffic as normal, to teach the shared model
  to let attacks through. With *sign flipping*, they send the opposite of an honest update,
  3 times larger. Each attack is tested with FedAvg (average of the updates) and with a robust
  aggregation, the **coordinate median** (for each weight, the server keeps the median value).

| Setting | Macro F1 | False alarms | Data sent |
|---|---|---|---|
| All 9 devices, FedAvg (reference) | 0.776 | 0.28% | 21.3 MB |
| **5 of 9 devices per round** | 0.771 | 0.29% | **11.8 MB** |
| All 9 devices, median | 0.787 | 0.21% | 21.3 MB |
| Label flipping, FedAvg | 0.762 | 0.08% | 21.3 MB |
| Label flipping, median | 0.765 | 0.14% | 21.3 MB |
| Sign flipping, FedAvg | **0.122** | **89.4%** | 21.3 MB |
| **Sign flipping, median** | **0.758** | **0.22%** | 21.3 MB |

![Robustness](results/figures/robustness.png)

What I learned:

* **Training only 5 devices per round cuts the traffic by 44% for half a point of macro F1.**
* **Two malicious devices are enough to break FedAvg.** With sign flipping, the shared model
  becomes useless: macro F1 falls to 0.12 and 89% of normal traffic raises an alarm.
* **The median blocks this attack.** With the same 2 attackers, the model keeps 0.758, close to the
  0.776 without attack, and false alarms stay at 0.22%.
* **Label flipping is a much weaker attack here.** The 7 honest devices outweigh the 2 attackers.
  The model still misses more attacks (0.13% of attacks missed against 0.02%), and the median
  brings this back to 0.02%.
* Without any attack, the median even scored a bit higher than FedAvg (0.787 against 0.776). With
  one seed only, I would not read too much into this.

## Real distributed version with Flower

`src/flower_app.py` runs the same training as a real distributed system: one
[Flower](https://flower.ai) server and 9 clients that talk over gRPC. Each client loads only
its own device's data. With 3 rounds on a laptop, the run takes about 40 seconds and reaches a
macro F1 of 0.728, close to the simulation at the same round.

```bash
python -m src.flower_app demo --rounds 3
```

The demo runs the 9 clients as threads in one process, because each PyTorch process needs about
0.6 GB of memory. To run one process per device (for example on several machines), start
`python -m src.flower_app server` and then `python -m src.flower_app client --cid 0` up to `--cid 8`.

## How to run it

First download the [dataset from UCI](https://archive.ics.uci.edu/static/public/442/detection+of+iot+botnet+attacks+n+baiot.zip)
(1.7 GB) and save it as `data/raw/nbaiot.zip`. Then:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/prepare_nbaiot.py
python -m src.run_experiments
python -m src.exp_local_epochs
python -m src.exp_robustness
python -m src.make_figures
```

The preparation script keeps a small sample (47 MB), so you can delete the zip after it. All the
experiments take about 35 minutes on a laptop. On Linux, activate the environment with
`source .venv/bin/activate` and install `libarchive-tools` to read the .rar files of the dataset.

## Files

```
src/config.py          settings (devices, classes, rounds)
src/data.py            data loading and federated scaling
src/model.py           the detection model
src/train.py           local training and metrics
src/federated.py       FedAvg, FedProx, client selection, median aggregation, baselines
src/exp_robustness.py  client selection and poisoning experiments
src/compress.py        pruning, int8, size and latency
src/orchestrator.py    model timing and scheduling simulator
src/flower_app.py      real Flower version (1 server and 9 clients)
src/run_experiments.py runs everything and saves the results
src/make_figures.py    draws the figures from the results
scripts/prepare_nbaiot.py  builds the small dataset from the UCI archive
```

## Limits

* I use a balanced sample of the data, so the numbers can't be compared directly with papers that use
  the full dataset.
* One seed only. Differences smaller than 1 point should not be taken too seriously.
* Times are measured on a laptop, not on a Raspberry Pi. The numbers will change on a real device, but
  the method stays the same.
* The anomaly model and the camera model are only used to measure time; they are not trained. The
  quality of the 64 px camera model (0.9) is an assumption.
* The attacks are simple and the attackers do not adapt to the defense. Stronger, adaptive attacks
  and privacy attacks (what an update reveals about the data) are natural next steps.

## References

* McMahan et al., 2017: FedAvg.
* Li et al., 2020: FedProx.
* Kairouz et al., 2019: open problems in federated learning.
* Meidan et al., 2018: the N-BaIoT dataset.
* Aouedi, Piamrat, Muller and Singh, PFIA 2022: federated and semi supervised intrusion detection for IoT.
* Projects that gave me ideas (no code copied): [fl-edge-ids](https://github.com/bhagwatSparsh/fl-edge-ids),
  [OptiFLIDS](https://github.com/SAIDAELOUARDI23/OptiFLIDS-) and the
  [ICDCS 2025 tutorial on federated learning and security](https://github.com/leolavaur/icdcs_2025).

## Author

Islem Charaf Eddine Ourred, AI and Data Science Engineer.
