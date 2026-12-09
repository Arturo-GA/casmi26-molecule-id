"""Pack public weighted spectra without changing peak masses, precision or window coverage."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from prepare import BANK, HERE, RUN, digest, load_json, metadata_catalogue, write_json
from run import merge_profiles

CACHE = HERE / "catalogue_cache"


def sources(complete):
    old = load_json(RUN / "simulation_receipt.json")
    for name, info in old["batches"].items():
        yield RUN / "profiles" / name, info["profiles_sha256"], RUN / "batches" / name, info["input_sha256"]
    if complete:
        final = load_json(CACHE / "complete.json")
        assert final["plan_sha256"] == digest(CACHE / "plan.json")
        for name, info in final["batches"].items():
            yield CACHE / "profiles" / name, info["sha256"], CACHE / "inputs" / name, info["input_sha256"]


def write_array(path, values):
    stage = path.with_suffix(".partial.npy")
    np.save(stage, values, allow_pickle=False)
    os.replace(stage, path)


def pack(complete):
    name = "full" if complete else "validation"
    out = CACHE / ("bank_" + name)
    out.mkdir(exist_ok=True)
    parent = metadata_catalogue()
    location = {s: row for row, s in enumerate(parent.smiles)}
    assert len(location) == len(parent.mass)
    attempted = np.zeros(len(parent.mass), dtype=bool)
    items = [None] * len(parent.mass)
    src = {}
    for path, expected, batch, batch_digest in sources(complete):
        assert digest(path) == expected and digest(batch) == batch_digest
        profiles = load_json(path)
        assert set(profiles) == set(load_json(batch))
        src[str(path.relative_to(HERE))] = expected
        for smiles, triplet in profiles.items():
            row = location[smiles]
            assert not attempted[row] and parent.offset[row+1] > parent.offset[row]
            attempted[row] = True
            if triplet is None:
                continue
            mz, weights = merge_profiles(triplet, float(parent.mass[row]))
            if len(mz) == 0:
                continue
            bins = np.rint(mz * 100).astype(np.uint32)
            assert np.array_equal(mz, bins.astype(np.float64)/100) and weights.dtype == np.float64
            assert np.isfinite(weights).all()
            items[row] = (bins, weights)
    if complete:
        assert np.array_equal(attempted, np.diff(parent.offset) > 0)
    counts = np.fromiter((len(i[0]) if i is not None else 0 for i in items), dtype=np.int64)
    assert counts.max() <= 60 and np.all(counts[~attempted] == 0)
    valid = [i for i in items if i is not None]
    arrays = dict(offset=np.r_[np.int64(0), np.cumsum(counts)], attempted=attempted,
                  mz_centi=np.concatenate([s[0] for s in valid]), weights=np.concatenate([s[1] for s in valid]))
    for k, arr in arrays.items():
        write_array(out / (k + ".npy"), arr)
    npy = {f.name: digest(f) for f in out.glob("*.npy")}
    info = dict(source_catalogue={p: digest(BANK / p) for p in ("par_mass.npy","par_off.npy","par_smiles.json")},
                sha256=npy, batch_sources=src, total_rows=len(items), attempted=int(attempted.sum()), usable=len(valid),
                peaks=int(counts.sum()), complete_original_catalogue=complete,
                scorer_sha256=digest(HERE.parent / "exp09/runtime/run.py"), packer_sha256=digest(Path(__file__)))
    write_json(out / "bank.json", info)
    print(name, info["attempted"], info["usable"], info["peaks"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["validation", "full"])
    pack(parser.parse_args().mode == "full")
