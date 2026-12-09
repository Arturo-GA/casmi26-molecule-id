"""Build the public ICEBERG cache independently of any competition query."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from prepare import BANK, PACKAGE, RUN, RUNTIME, digest, load_json, metadata_catalogue, write_json

OUT = Path(__file__).resolve().parent / "catalogue_cache"


def plan():
    src = load_json(RUN / "inference_freeze.json")
    from prepare import ROOT
    assert all(digest(ROOT / name) == h for name, h in src["files"].items())
    cat = metadata_catalogue()
    known = np.diff(cat.offset) > 0
    assert int(known.sum()) == 354938
    precomputed = set()
    previous = load_json(RUN / "simulation_receipt.json")
    for name, rec in previous["batches"].items():
        path = RUN / "batches" / name
        assert digest(path) == rec["input_sha256"] and digest(RUN / "profiles" / name) == rec["profiles_sha256"]
        assert rec["complete_triplets"] == rec["structures"]
        precomputed.update(load_json(path))
    rows = [cat.smiles[i] for i in cat.order if known[i] and cat.smiles[i] not in precomputed]
    assert len(set(rows)) == len(rows) and len(rows) + len(precomputed) == int(known.sum())
    batches = {}
    for start in range(0, len(rows), 1750):
        name = f"{start // 1750:03d}.json"
        path = OUT / "inputs" / name
        write_json(path, rows[start:start + 1750])
        batches[name] = digest(path)
    write_json(OUT / "plan.json", dict(registry_sha256=digest(BANK / "par_smiles.json"), reused=len(precomputed),
               pending=len(rows), source_sha256=digest(RUN / "inference_freeze.json"),
               reusable_outputs_sha256=digest(RUN / "simulation_receipt.json"), batches=batches))


def simulate(limit):
    plan()
    cache = load_json(OUT / "plan.json")
    dest = OUT / "profiles"
    dest.mkdir(exist_ok=True)
    for i, (name, expected) in enumerate(cache["batches"].items()):
        if limit is not None and i >= limit:
            break
        src = OUT / "inputs" / name
        path = dest / name
        assert digest(src) == expected
        receipt = path.with_suffix(".receipt.json")
        if receipt.is_file():
            info = load_json(receipt)
            assert digest(path) == info["sha256"] and info["input_sha256"] == expected
            continue
        tmp = path.with_suffix(".partial.json")
        started = time.monotonic()
        with path.with_suffix(".log").open("wb") as handle:
            subprocess.run([sys.executable, "-B", str(RUNTIME / "simulate.py"), str(PACKAGE), str(src), str(tmp),
                            str(PACKAGE / "site"), "cuda:0", "7200"], check=True, stdout=handle, stderr=subprocess.STDOUT)
        profiles = load_json(tmp)
        assert set(profiles) == set(load_json(src))
        for v in profiles.values():
            if v is not None:
                assert len(v) == 3 and all(len(m) > 0 and len(m) == len(w) and np.isfinite(m).all() and
                                           np.isfinite(w).all() and min(w) >= 0 for m, w in v)
        tmp.replace(path)
        complete = sum(v is not None for v in profiles.values())
        write_json(receipt, dict(sha256=digest(path), input_sha256=expected, structures=len(profiles),
                                 complete=complete, elapsed_seconds=round(time.monotonic() - started, 2)))
        print(f"{i + 1}/{len(cache['batches'])}: {complete}/{len(profiles)}", flush=True)
    if limit is None:
        reports = {n: load_json((dest / n).with_suffix(".receipt.json")) for n in cache["batches"]}
        write_json(OUT / "complete.json", dict(plan_sha256=digest(OUT / "plan.json"), batches=reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    simulate(parser.parse_args().limit)
