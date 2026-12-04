"""Shared settings for the whole project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = Path(os.environ.get("NBAIOT_PROC", ROOT / "data" / "processed"))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
FIG_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"

# The 9 real IoT devices of N-BaIoT. Each device is one federated client.
DEVICES = [
    "Danmini_Doorbell",
    "Ecobee_Thermostat",
    "Ennio_Doorbell",
    "Philips_B120N10_Baby_Monitor",
    "Provision_PT_737E_Security_Camera",
    "Provision_PT_838_Security_Camera",
    "Samsung_SNH_1011_N_Webcam",
    "SimpleHome_XCS7_1002_WHT_Security_Camera",
    "SimpleHome_XCS7_1003_WHT_Security_Camera",
]

# 11 classes: benign traffic + 5 BASHLITE (gafgyt) attacks + 5 Mirai attacks.
CLASSES = [
    "benign",
    "gafgyt_combo", "gafgyt_junk", "gafgyt_scan", "gafgyt_tcp", "gafgyt_udp",
    "mirai_ack", "mirai_scan", "mirai_syn", "mirai_udp", "mirai_udpplain",
]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
N_FEATURES = 115

# Rows kept per (device, class). Keeps the processed data small (8 GB disk budget).
ROWS_PER_CLASS = 4000
TEST_FRACTION = 0.2
SEED = 42

# Federated training
ROUNDS = 30
LOCAL_EPOCHS = 1
BATCH_SIZE = 256
LR = 1e-3
FEDPROX_MU = 0.01
