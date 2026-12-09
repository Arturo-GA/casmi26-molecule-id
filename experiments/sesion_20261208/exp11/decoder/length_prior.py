"""Empirical conditional SAFE token-length distribution from official TRAIN."""

import argparse
from hashlib import sha256
import heapq
import json
from pathlib import Path

from common import ATOMS, HERE, configure, digest, formula_counts, tokenizer

configure()
import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
import safe

SAMPLE_SIZE = 4096
K_NEIGHBOURS = 48
SCALE = np.array([3, 6, 1, 2] + [1] * (len(ATOMS) - 4), dtype=float)


def fit(train):
    values = set(pq.read_table(train, columns=["normalized_smiles"])["normalized_smiles"].unique().drop_null().to_pylist())
    selected = heapq.nsmallest(SAMPLE_SIZE, values,
                               key=lambda s: sha256(("frigid-length-casmi-v1:" + s).encode()).digest())
    tk = tokenizer()
    converter = safe.SAFEConverter(ignore_stereo=True)
    counts, lengths = [], []
    RDLogger.DisableLog("rdApp.*")
    for smiles in selected:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or "." in smiles:
            continue
        n = formula_counts(CalcMolFormula(mol))
        if n is None:
            continue
        try:
            encoded = converter.encoder(smiles, allow_empty=True)
            length = len(tk.encode(encoded))
        except (TypeError, ValueError, safe.SAFEEncodeError):
            continue
        if 4 <= length <= 256:
            counts.append(n)
            lengths.append(length)
    if len(lengths) < 3000:
        raise RuntimeError(f"Unexpectedly few usable TRAIN lengths: {len(lengths)}")
    return np.asarray(counts, dtype=np.int16), np.asarray(lengths, dtype=np.int16), selected


def draw(count, data, lengths, rng, size, max_length):
    distances = np.abs(np.asarray(count) - data).dot(1 / SCALE)
    idx = np.argsort(distances, kind="stable")[:K_NEIGHBOURS]
    values = lengths[idx]
    weights = 1 / (0.5 + distances[idx]) ** 2
    # A small fixed jitter preserves support between empirical bins.
    sampled = rng.choice(values, p=weights / weights.sum(), size=size) + rng.integers(-2, 3, size=size)
    return np.clip(sampled, 4, max_length).astype(int).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    args = parser.parse_args()
    counts, lengths, selected = fit(args.train)
    dest = HERE / "train_length_prior.npz"
    np.savez_compressed(dest, counts=counts, lengths=lengths)
    receipt = dict(source="official CASMI TRAIN (normalized_smiles only)",
                   train_sha256=digest(args.train), requested=SAMPLE_SIZE, usable=len(lengths),
                   sample_sha256=sha256(("\n".join(selected) + "\n").encode()).hexdigest(),
                   prior_sha256=digest(dest), min_tokens=int(lengths.min()), max_tokens=int(lengths.max()),
                   median_tokens=float(np.median(lengths)), atom_order=ATOMS,
                   distance_scale=SCALE.tolist(), n_neighbours=K_NEIGHBOURS, jitter=2)
    (HERE / "length_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
