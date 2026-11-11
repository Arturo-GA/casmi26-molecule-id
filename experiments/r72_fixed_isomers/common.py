import hashlib
import json
import os
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "ARROW_NUM_THREADS"):
    os.environ[name] = "1"


def offline(*args, **kwargs):
    raise RuntimeError("R72 is offline")


socket.socket.connect = offline
socket.socket.connect_ex = offline
socket.getaddrinfo = offline
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "run"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "tools"))
PROTON = 1.007276466621
FAMILIES = ("coumarin", "amine", "cephem")
TRAIN = ROOT / "data/train.parquet"
PV = ROOT / "experiments/r69_fresh_mass_confirmation/output_producer_v1/eng/pv.py"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def put(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        file.write("\n")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()
