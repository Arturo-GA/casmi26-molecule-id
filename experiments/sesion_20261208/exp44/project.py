"""Pair sodium-retaining and proton-transferring fragment ions without query identities."""
from collections import defaultdict
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from source_windows import HERE, ROOT, NA, structure

sys.path.insert(0, str(ROOT / "exp09/runtime"))
from sim_core import Catalogue, PROTON, prepare_scan, compare_rows
from metric_key import metric_key

H_ION, NA_ION = "[M+H]+", "[M+Na]+"
SHIFT = NA - PROTON
CAT = ROOT / "exp01/data/ice"
REPO = Path("C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id")
canonical = lru_cache(None)(metric_key)


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write(path, data):
    payload = (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes() != payload:
        raise ValueError(f"Frozen content changed for {path}")
    path.write_bytes(payload)


def read_sources():
    files = {}
    for source in ("tuebingen","nihnp","enveda"):
        sme = {}
        scans = defaultdict(lambda: defaultdict(list))
        if source == "enveda":
            fields = ["inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
            records = pq.read_table(REPO / "data/train.parquet", columns=fields,
                filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pylist()
            items = ((r["inchikey14"],r["normalized_smiles"],r["adduct"],r["precursor_mz"],r["ms2_mzs"],
                      r["ms2_normalized_intensities"]) for r in records)
        else:
            src = ROOT / "external" / f"{source}_ms2.jsonl"
            records = [json.loads(line) for line in src.read_bytes().splitlines()]
            items = ((structure(r["smiles"])[1],r["smiles"],r["adduct"],r["precursor"],r["mz"],r["intensity"])
                     for r in records if r["adduct"] in (H_ION,NA_ION))
        for raw,smi,ad,prec,mz,inten in items:
            if not raw or ad not in (H_ION,NA_ION) or not prec or not np.isfinite(prec): continue
            mid = sha256((source+":"+raw).encode()).hexdigest()[:20]
            peaks,weight = prepare_scan(prec,mz,inten)
            if len(peaks) < 3: continue
            scans[mid][ad].append((float(prec),peaks.tolist(),weight.tolist()))
            sme[mid] = (raw,smi)
        retained = {mid:g for mid,g in scans.items() if H_ION in g and NA_ION in g}
        files[source] = retained
        write(HERE/f"{source}_blind.json",retained)
        write(HERE/f"{source}_labels.json",{mid:sme[mid] for mid in retained})
    return files


def near(targets, observed):
    return np.searchsorted(observed, targets+.02,side="right") > np.searchsorted(observed, targets-.02)


def projection(protons, sodium, mode, donor_shift=0):
    matched = np.unique(np.concatenate([p for _,p,_ in protons]))
    output = []
    for _,mz,w in sodium:
        mz = np.asarray(mz) + donor_shift
        w = np.asarray(w)
        if mode == "coherent":
            same, shifted = near(mz,matched), near(mz-SHIFT,matched)
            keep = same ^ shifted
            mz = np.where(shifted,mz-SHIFT,mz)[keep]
            w = w[keep]
        elif mode == "translated":
            mz = mz-SHIFT
        keep = mz>0
        if keep.sum() < 3: continue
        mz,w = mz[keep],w[keep]
        bins = np.round(mz,4)
        distinct,assignment = np.unique(bins,return_inverse=True)
        w = np.sqrt(np.bincount(assignment,weights=w*w))
        if len(distinct) >= 3: output.append((0,distinct,w/np.linalg.norm(w)))
    return output


def top25(rows, scores, smiles):
    # Reduce duplicate rows by canonical connectivity, retaining all boundary ties.
    ordered = np.argsort(-scores,kind="stable")
    kept, cutoff = {}, None
    for i in ordered:
        value = float(scores[i])
        if value <= 0 or (cutoff is not None and value < cutoff): break
        key = canonical(smiles[rows[i]])
        if key and key not in kept: kept[key] = value
        if cutoff is None and len(kept) >= 25: cutoff = value
    return kept


def predict():
    build = json.loads((CAT/"BUILD.json").read_bytes())
    for name in ("par_mass.npy","par_mz.npy","par_off.npy","par_w.npy","par_smiles.json"):
        assert sha(CAT/name)==build["sha256"][name]
    def array(n): return np.load(CAT/f"par_{n}.npy",mmap_mode="r")
    bank = Catalogue(array("mass"),json.loads((CAT/"par_smiles.json").read_bytes()),array("off"),array("mz"),array("w"))
    receipt = dict(protocol=sha(HERE/"PROTOCOL.md"),code=sha(Path(__file__)),bank=sha(CAT/"BUILD.json"),panels={})
    for source,groups in read_sources().items():
        mass = {mid:float(np.median([v[0]-(PROTON if ad==H_ION else NA) for ad,L in g.items() for v in L]))
                for mid,g in groups.items()}
        result = {}
        for mid,g in sorted(groups.items()):
            rows=bank.window(mass[mid])
            rows=rows[bank.offset[rows+1]>bank.offset[rows]]
            h,n = g[H_ION],g[NA_ION]
            donor=min((m for m in groups if m!=mid),key=lambda m:(abs(mass[m]-mass[mid]),m))
            def score(views):
                values=np.zeros(len(rows))
                for _,mz,w in views:
                    values+=compare_rows(rows,bank.offset,bank.mz,bank.weight,np.asarray(mz),
                                         np.asarray(w),mass[mid]+PROTON-1.5)
                return values/len(views)
            primary=score(h)
            rankings={"proton":top25(rows,primary,bank.smiles)}
            evidence={}
            for arm,views in (("coherent",projection(h,n,"coherent")),("translated",projection(h,n,"translated")),
                    ("direct",projection(h,n,"direct")),("donor",projection(h,groups[donor][NA_ION],"coherent",mass[mid]-mass[donor]))):
                values=(primary+score(views))/2 if views else primary
                rankings[arm]=top25(rows,values,bank.smiles)
                evidence[arm]=[len(v[1]) for v in views]
            result[mid]=dict(rows=len(rows),donor=donor,evidence=evidence,rankings=rankings)
        target=HERE/f"{source}_scores.json"
        write(target,result)
        receipt["panels"][source]=dict(queries=len(groups),blind=sha(HERE/f"{source}_blind.json"),scores=sha(target))
        print(source,len(groups),flush=True)
    write(HERE/"freeze.json",receipt)


if __name__=="__main__":
    predict()
