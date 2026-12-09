"""Simulate all frozen parent-probe products with public ICEBERG msg_all."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from census import HERE, ROOT, sha


PACKAGE = ROOT / "exp01/competition_candidate/audit"
RUNNER = ROOT / "exp09/runtime/simulate.py"
RUN = HERE / "simulation"
PANELS = ("rypar", "ciead", "myco")
BATCH_SIZE = 1750
WEIGHTS = {"gen.pt": "deef0451c1870d2125653bb212c9d95c5b5d9bf80156dfa9b22fedda7db49bea",
           "inten.pt": "c49e330e049d3a8b0095026ed694fcf70045c24305354853732aaa5f89d55068"}


def write(path, payload):
    binary = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    if path.is_file() and path.read_bytes() != binary:
        raise ValueError(f"Frozen content differs at {path}")
    if not path.is_file():
        path.write_bytes(binary)


def prepare():
    RUN.mkdir(exist_ok=True)
    for folder in (RUN / "batches", RUN / "profiles"):
        folder.mkdir(exist_ok=True)
    paths = [HERE / f"{p}_blind_generation.json" for p in PANELS]
    structures, panel_count = {}, {}
    for panel, path in zip(PANELS, paths, strict=True):
        stage = json.loads(path.read_bytes())["records"]
        products = [c for row in stage for c in row["products"].values()]
        ordered = sorted(products, key=lambda c: c["parent_rank"])
        panel_count[panel] = len({c["smiles"] for c in ordered})
        for product in ordered:
            structures.setdefault(product["smiles"], None)
    batches, smiles = {}, list(structures)
    for i, start in enumerate(range(0, len(smiles), BATCH_SIZE)):
        path = RUN / "batches" / f"{i:03d}.json"
        batch = smiles[start:start+BATCH_SIZE]
        write(path, batch)
        batches[path.name] = {"structures": len(batch), "input_sha256": sha(path)}
    weight_paths = [PACKAGE / "ckpt" / name for name in WEIGHTS]
    assert all(sha(p) == WEIGHTS[p.name] for p in weight_paths)
    files = [*paths, *weight_paths, RUNNER, PACKAGE / "ice_runner.py", Path(__file__)]
    freeze = dict(total=len(smiles), per_panel=panel_count, batches=batches,
                  hashes={str(p.relative_to(ROOT)): sha(p) for p in files},
                  device="local RTX", method="public msg_all QTOF [M+H]+ 20/40/60 eV")
    write(RUN / "freeze.json", freeze)
    print(freeze["total"], "structures;", len(batches), "batches;", flush=True)
    return freeze


def simulate_all(limit):
    freeze = prepare()
    for count, (name, info) in enumerate(freeze["batches"].items(), 1):
        if limit is not None and count > limit:
            break
        src = RUN / "batches" / name
        out = RUN / "profiles" / name
        partial = out.with_suffix(".partial.json")
        receipt = out.with_suffix(".receipt.json")
        assert sha(src) == info["input_sha256"]
        if receipt.is_file():
            previous = json.loads(receipt.read_bytes())
            assert previous["profile_sha256"] == sha(out) and previous["input_sha256"] == sha(src)
            continue
        if out.is_file() or partial.is_file():
            raise FileExistsError(f"Unfinished results for {name}")
        start = time.monotonic()
        log = out.with_suffix(".log")
        with log.open("wb") as output:
            subprocess.run([sys.executable, "-B", str(RUNNER), str(PACKAGE), str(src), str(partial),
                            str(PACKAGE / "site"), "cuda:0", "7200"], stdout=output,
                           stderr=subprocess.STDOUT, check=True)
        results = json.loads(partial.read_bytes())
        assert set(results) == set(json.loads(src.read_bytes()))
        partial.rename(out)
        recorded = dict(**info, profile_sha256=sha(out), complete=sum(v is not None for v in results.values()),
                        log_sha256=sha(log), elapsed_seconds=round(time.monotonic()-start, 2))
        write(receipt, recorded)
        print(name, recorded, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--limit-batches", type=int)
    a = p.parse_args()
    prepare() if a.prepare else simulate_all(a.limit_batches)
