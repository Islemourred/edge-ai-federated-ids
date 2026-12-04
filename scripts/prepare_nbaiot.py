"""Build a small, balanced copy of N-BaIoT (one file per device) from the UCI archive.

The full dataset is several GB. To stay within a small disk budget, each attack file is
extracted one at a time, ROWS_PER_CLASS random rows are kept, and the temporary files
are deleted right away. The UCI zip stores the attacks as .rar archives; they are read
with Windows' built-in bsdtar (libarchive), so no extra tool is needed.

Usage (from the project root):  python scripts/prepare_nbaiot.py
"""
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (CLASS_TO_ID, DEVICES, N_FEATURES, PROC_DIR, RAW_DIR,  # noqa: E402
                        ROWS_PER_CLASS, SEED, TEST_FRACTION)

ZIP_PATH = RAW_DIR / "nbaiot.zip"
# Windows' bsdtar (libarchive) can read .rar; GNU tar (e.g. from Git Bash) cannot.
TAR = r"C:\Windows\System32\tar.exe" if sys.platform == "win32" else (shutil.which("bsdtar") or "bsdtar")


def sample_csv(path_or_buf, rng):
    df = pd.read_csv(path_or_buf, dtype=np.float32)
    if df.shape[1] != N_FEATURES:
        raise ValueError(f"expected {N_FEATURES} columns, got {df.shape[1]}")
    if len(df) > ROWS_PER_CLASS:
        df = df.sample(n=ROWS_PER_CLASS, random_state=int(rng.integers(1 << 31)))
    return df.to_numpy(np.float32)


def members_for(zf, device):
    key = device.lower()
    return [n for n in zf.namelist() if key in n.lower().replace(" ", "_")]


def process_device(zf, device, rng, tmp):
    names = members_for(zf, device)
    if not names:
        raise FileNotFoundError(f"{device} not found in the zip")
    Xs, ys = [], []
    benign = [n for n in names if n.lower().endswith("benign_traffic.csv")][0]
    with zf.open(benign) as f:
        Xs.append(sample_csv(f, rng)); ys.append(np.full(len(Xs[-1]), CLASS_TO_ID["benign"]))
    for family in ("gafgyt", "mirai"):
        rar = [n for n in names if n.lower().endswith(f"{family}_attacks.rar")]
        if not rar:  # two devices were never infected by Mirai
            print(f"    {device}: no {family} attacks")
            continue
        work = Path(tempfile.mkdtemp(dir=tmp))
        rar_path = work / "a.rar"
        with zf.open(rar[0]) as src, open(rar_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
        subprocess.run([TAR, "-xf", str(rar_path), "-C", str(work)], check=True)
        for csv in sorted(work.rglob("*.csv")):
            cls = f"{family}_{csv.stem.lower()}"
            if cls not in CLASS_TO_ID:
                print(f"    skip unknown file {csv.name}")
                continue
            X = sample_csv(csv, rng)
            Xs.append(X); ys.append(np.full(len(X), CLASS_TO_ID[cls]))
        shutil.rmtree(work, ignore_errors=True)
    X = np.concatenate(Xs); y = np.concatenate(ys).astype(np.int64)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_FRACTION, stratify=y, random_state=SEED)
    np.savez_compressed(PROC_DIR / f"{device}.npz", X_train=Xtr, y_train=ytr, X_test=Xte, y_test=yte)
    print(f"  {device}: {len(y)} rows, {len(np.unique(y))} classes")


def main():
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    tmp = RAW_DIR / "tmp"
    tmp.mkdir(exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        inner = [n for n in zf.namelist() if n.lower().endswith(".zip")]
        if inner and not any(n.lower().endswith(".csv") for n in zf.namelist()):
            raise SystemExit(f"Nested zip found ({inner[:3]}). Extract it first.")
        for d in DEVICES:
            out = PROC_DIR / f"{d}.npz"
            if out.exists():
                print(f"  {d}: already done")
                continue
            process_device(zf, d, rng, tmp)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
