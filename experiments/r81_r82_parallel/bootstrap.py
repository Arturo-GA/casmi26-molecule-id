"""Execute a sealed training packet from the competition mount and pinned RDKit wheel."""
import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path


def launch(blob, digest):
    raw = zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(raw).hexdigest() == digest
    payload = json.loads(raw)
    arm, pins = payload["arm"], payload["pins"]
    mounts = Path("/kaggle/input")
    output = Path("/kaggle/working")
    tmp = Path(tempfile.mkdtemp(prefix=arm + "_", dir="/kaggle/temp" if Path("/kaggle/temp").exists() else None))
    wheels = list(mounts.rglob("rdkit*.whl"))
    cp = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheel, = [w for w in wheels if "2026.3.3" in w.name and (cp in w.name or "abi3" in w.name)]
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--target", str(tmp / "deps"), str(wheel)], check=True)
    train_file, = [p for p in mounts.rglob("train.parquet") if "enveda-casmi26-molecule-id-mass-spectra" in str(p).lower()]
    for name, key in [("features.py", "features"), ("train.py", "trainer"), ("plan.npz", "plan")]:
        body = base64.b64decode(payload[name])
        assert hashlib.sha256(body).hexdigest() == pins[key], name
        (tmp / name).write_bytes(body)
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "2"
    sys.path[:0] = [str(tmp / "deps"), str(tmp)]
    from train import run
    run(arm, train_file, tmp / "plan.npz", output, pins)
