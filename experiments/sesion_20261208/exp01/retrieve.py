"""Rank spectra of intact molecules in observed-mass windows. Never reads gold in ranking."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parent / ".numba_cache"))
from numba import njit
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

from catalogues import PROTON, prepare_ice, load_lotus

OUT = Path(__file__).resolve().parent / "results"
REPO = Path(r"C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id")
SUPPORTED = {"[M+H]+": "pos", "[M-H]-": "neg"}


@njit(cache=True)
def compare_rows(rows, off, mz, weight, query_mz, query_weight, pred_cutoff):
    result = np.zeros(len(rows))
    for k, row in enumerate(rows):
        j, stop = off[row], off[row+1]
        i = 0
        norm, dot = 0.0, 0.0
        while j < stop and mz[j] < pred_cutoff:
            norm += weight[j] ** 2
            while i < len(query_mz) and query_mz[i] < mz[j] - 0.02:
                i += 1
            if i < len(query_mz) and query_mz[i] <= mz[j] + 0.02:
                dot += weight[j] * query_weight[i]
                i += 1
            j += 1
        if norm > 0:
            result[k] = dot / np.sqrt(norm)
    return result


def prepare_scan(precursor, mz, intensity):
    mz = np.asarray(mz, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    keep = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (mz < precursor - 1.5) & (intensity > 0)
    order = np.argsort(mz[keep], kind="stable")
    v = np.sqrt(intensity[keep][order])
    if len(v):
        v /= np.linalg.norm(v)
    return mz[keep][order], v


def enveda_queries(repo):
    fields = ["inchikey14", "normalized_smiles", "precursor_mz", "adduct", "ms2_mzs",
              "ms2_normalized_intensities"]
    return pq.read_table(repo / "data/train.parquet", columns=fields,
                         filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pylist()


def external_queries(path):
    @lru_cache(maxsize=None)
    def raw_key(smiles):
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToInchiKey(mol)[:14] if mol is not None else None
    result = []
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        key = raw_key(r["smiles"])
        if key:
            result.append(dict(inchikey14=key, normalized_smiles=r["smiles"], precursor_mz=r["precursor"],
                               adduct=r["adduct"], ms2_mzs=r["mz"], ms2_normalized_intensities=r["intensity"]))
    return result


def make_queries(rows, repo):
    sys.path.insert(0, str(repo / "kaggle"))
    from casmi26_retrieval import neutral_mass
    groups = defaultdict(list)
    for r in rows:
        groups[r["inchikey14"]].append(r)
    queries, truth = {}, []
    for key, group in sorted(groups.items()):
        masses = neutral_mass([r["precursor_mz"] for r in group], [r["adduct"] for r in group])
        finite = masses[np.isfinite(masses)]
        mass = float(np.median(finite)) if len(finite) else np.nan
        views = defaultdict(list)
        for r in group:
            if r["adduct"] in SUPPORTED:
                scan = prepare_scan(r["precursor_mz"], r["ms2_mzs"], r["ms2_normalized_intensities"])
                if len(scan[0]):
                    views[SUPPORTED[r["adduct"]]].append(scan)
        queries[key] = (mass, views)
        truth.append((key, group[0]["normalized_smiles"], mass, len(group),
                      len(views.get("pos", ())), len(views.get("neg", ()))))
    meta = pd.DataFrame(truth, columns=["query_raw_key","truth_smiles","neutral_mass","scans","npos","nneg"])
    return queries, meta


def rank_catalogue(queries, catalogues, emit):
    for key, (mass, views) in queries.items():
        if not np.isfinite(mass):
            continue
        for mode, cat in catalogues.items():
            if mode not in views:
                continue
            rows = cat.window(mass)
            # Keep the same candidate set for coverage and the permuted control.
            has_spectrum = cat.offset[rows+1] > cat.offset[rows]
            rows = rows[has_spectrum]
            if not len(rows):
                continue
            cutoff = mass + (PROTON if mode == "pos" else -PROTON) - 1.5
            score = np.zeros(len(rows))
            for m, v in views[mode]:
                score += compare_rows(rows, cat.offset, cat.mz, cat.weight, m, v, cutoff)
            score /= len(views[mode])
            for idx, value in zip(rows, score):
                emit((key, cat.smiles[idx], mode, value))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=REPO)
    p.add_argument("--external", type=Path)
    p.add_argument("--panel", default="np")
    p.add_argument("--source", choices=["ice", "lotus"], required=True)
    args = p.parse_args()
    RDLogger.DisableLog("rdApp.*")
    OUT.mkdir(exist_ok=True)
    rows = external_queries(args.external) if args.external else enveda_queries(args.repo)
    queries, truth = make_queries(rows, args.repo)
    truth.to_parquet(OUT / f"{args.panel}_queries.parquet", index=False)
    print("panel", args.panel, "identities", len(queries), "spectra", len(rows), flush=True)
    cats = ({"pos": prepare_ice()} if args.source == "ice" else
            {mode: load_lotus(mode) for mode in ("pos","neg")})
    results = []
    rank_catalogue(queries, cats, results.append)
    scores = pd.DataFrame(results, columns=["query_raw_key", "source_smiles", "mode", "score"])
    scores = scores.groupby(["query_raw_key", "source_smiles","mode"], as_index=False).score.max()
    scores = scores.groupby(["query_raw_key", "source_smiles"], as_index=False).score.mean()
    scores.to_parquet(OUT / f"{args.panel}_{args.source}.parquet", index=False)
    if args.panel == "np" and args.source == "lotus":
        scores[["query_raw_key","source_smiles"]].to_parquet(OUT / "lotus_candidates.parquet", index=False)
    print(args.source, "pairs", len(scores), flush=True)


if __name__ == "__main__":
    main()
