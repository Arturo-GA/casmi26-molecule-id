from array import array
from pathlib import Path
import argparse
import hashlib
import json
import os
import zipfile

import numpy as np
import pandas as pd

from fetch_lotus import FILES

DATA = Path(__file__).resolve().parent / "data"
PROTON = 1.0072764666


class Catalogue:
    def __init__(self, mass, smiles, offset, mz, weight):
        self.mass = np.asarray(mass)
        self.smiles = smiles
        self.order = np.argsort(self.mass, kind="stable")
        self.sorted_mass = self.mass[self.order]
        self.offset, self.mz, self.weight = offset, mz, weight

    def window(self, mass):
        tol = mass * 1e-5
        a = self.sorted_mass.searchsorted(mass - tol)
        b = self.sorted_mass.searchsorted(mass + tol, side="right")
        return self.order[a:b]


def prepare_ice():
    root = DATA / "ice"
    root.mkdir(exist_ok=True)
    with zipfile.ZipFile(DATA / "casmi26-parent-sim.zip") as archive:
        manifest = json.loads(archive.read("BUILD.json"))
        for name, expected in manifest["sha256"].items():
            if not (root / name).exists():
                archive.extract(name, root)
            with (root / name).open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                    raise ValueError("ICEBERG integrity error: " + name)
        (root / "BUILD.json").write_bytes(archive.read("BUILD.json"))
    arr = lambda stem: np.load(root / f"par_{stem}.npy", mmap_mode="r")
    return Catalogue(arr("mass"), json.loads((root / "par_smiles.json").read_bytes()),
                     arr("off"), arr("mz"), arr("w"))


def index_lotus(mode):
    path = DATA / f"isdb_lotus_{mode}_energySum.mgf"
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "md5").hexdigest() != FILES[mode]:
            raise ValueError(f"Unverified input: {path}")
    target = DATA / ("lotus_" + mode)
    target.mkdir(exist_ok=True)
    mark = target / "complete.json"
    if mark.exists():
        return
    neutral, smiles, offset = array("d"), [], array("q", [0])
    masses, weights = array("f"), array("f")
    skipped = 0
    adduct = "[M+H]+" if mode == "pos" else "[M-H]-"
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line == "BEGIN IONS":
                meta, peaks, values = {}, [], []
            elif line == "END IONS":
                if meta.get("ADDUCT") != adduct or not meta.get("SMILES"):
                    skipped += 1
                    continue
                cutoff = float(meta["PRECURSOR_MZ"]) - 1.5
                pairs = sorted((m, v) for m, v in zip(peaks, values) if 0 < m < cutoff and v > 0)
                masses.extend(m for m, _ in pairs)
                weights.extend(v ** 0.5 for _, v in pairs)
                neutral.append(float(meta["PARENT_MASS"]))
                smiles.append(meta["SMILES"])
                offset.append(len(masses))
            elif line and line[0].isdigit():
                pair = line.split()
                peaks.append(float(pair[0]))
                values.append(float(pair[1]))
            elif "=" in line:
                k, v = line.split("=", 1)
                if k in {"ADDUCT", "SMILES", "PRECURSOR_MZ", "PARENT_MASS"}:
                    meta[k] = v
    for name, val in [("mass", neutral), ("offset", offset), ("mz", masses), ("weight", weights)]:
        np.save(target / name, np.asarray(val))
    pd.DataFrame({"smiles": smiles}).to_parquet(target / "identities.parquet", index=False)
    mark.write_text(json.dumps({"input_md5": FILES[mode], "rows": len(smiles),
                                "peaks": len(masses), "skipped": skipped}), encoding="utf-8")
    print(target.name, mark.read_text(), flush=True)


def load_lotus(mode):
    root = DATA / ("lotus_" + mode)
    if json.loads((root / "complete.json").read_text())["input_md5"] != FILES[mode]:
        raise ValueError("index/source mismatch")
    arr = lambda name: np.load(root / f"{name}.npy", mmap_mode="r")
    return Catalogue(arr("mass"), pd.read_parquet(root / "identities.parquet").smiles.tolist(),
                     arr("offset"), arr("mz"), arr("weight"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pos", "neg"))
    index_lotus(parser.parse_args().mode)
