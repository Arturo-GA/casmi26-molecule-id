"""Acquisition-matched public training inputs and exact product/neutral-loss peak tokens."""
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
R86 = HERE.parent / "r86_inverse_fingerprint"
sys.path.insert(0, str(R86))
from shared import CACHE85, R85, ROOT, WORK as WORK86, read, save, sha
from compare import ADDUCT_MASS
from conditions import energy_values, setting
from features import fingerprint, spectrum_vector

WORK = ROOT / ".cache/r87_r88"
RESULTS = HERE / "results"
WORK.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


def peak_tokens(precursor, mz, intensity):
    mz, intensity = np.asarray(mz, dtype=float), np.asarray(intensity, dtype=float)
    keep = (mz>0) & (mz<precursor-.5) & (intensity>=.01) & np.isfinite(intensity)
    mz, intensity = mz[keep], intensity[keep]
    if len(mz)<5:
        return None
    top = np.lexsort((mz, -intensity))[:32]
    values = np.zeros((32,3), dtype=np.float32)
    values[:len(top)] = np.stack([mz[top], precursor-mz[top], np.sqrt(intensity[top])], axis=1)
    return values


def build():
    pins = read(R85/"references.json")
    path = ROOT/"data/train.parquet"
    plan = CACHE85/"net_plan.npz"
    assert sha(path)==pins["train"] and sha(plan)==pins["plan"]
    with np.load(plan, allow_pickle=False) as z:
        ids, codes, val, names = (z[k].copy() for k in ("row","cond","validation","names"))
    n = len(ids)
    bits = np.zeros((n,2048),np.uint8)
    spec = np.zeros((n,1024),np.float32)
    peaks = np.zeros((n,32,3),np.float32)
    precursor = np.zeros(n,np.float32)
    ok = np.zeros(n,bool)
    src = pq.ParquetFile(path)
    offset = 0
    cols = ["normalized_smiles","ingest_lib","instrument_type","adduct","ionization_mode","collision_energy_ev",
            "collision_energy_orig","collision_energy_orig_units","precursor_mz","ms2_mzs","ms2_normalized_intensities"]
    for group in range(src.num_row_groups):
        size = src.metadata.row_group(group).num_rows
        a,b = ids.searchsorted([offset,offset+size])
        if b>a:
            batch = src.read_row_group(group,columns=cols).take(pa.array(ids[a:b]-offset))
            for i,r in enumerate(batch.to_pylist(),a):
                ev = energy_values(r["collision_energy_ev"],r["collision_energy_orig"],r["collision_energy_orig_units"])
                assert r["instrument_type"]=="timsTOF" and r["ingest_lib"]=="enveda-180" and setting(r["adduct"],ev)==names[codes[i]]
                v = spectrum_vector(r["precursor_mz"],r["ms2_mzs"],r["ms2_normalized_intensities"])
                fp = fingerprint(r["normalized_smiles"])
                if v is None or fp is None:
                    continue
                tok = peak_tokens(r["precursor_mz"],r["ms2_mzs"],r["ms2_normalized_intensities"])
                assert tok is not None
                spec[i],bits[i],peaks[i],ok[i] = v,fp,tok,True
                precursor[i] = r["precursor_mz"]-ADDUCT_MASS[r["adduct"]]
        offset += size
    v = val[ok].astype(bool)
    previous = read(R85/"net_receipt.json")
    assert (int((~v).sum()),int(v.sum()))==(previous["fit"],previous["validation"])
    fp = bits[ok]
    _, identical = np.unique(np.packbits(fp,axis=1),axis=0,return_inverse=True)
    assert np.isfinite(peaks[ok]).all() and (precursor[ok]>0).all()
    out = WORK/"training.npz"
    np.savez(out, bits=fp, spec=spec[ok], peaks=peaks[ok], mass=precursor[ok], group=identical,
             settings=codes[ok], validation=v, names=names)
    save(RESULTS/"inputs.json",dict(spectra=sha(out),fit=int((~v).sum()),validation=int(v.sum()),plan=pins["plan"],
         source=pins["train"],protocol=sha(HERE/"PROTOCOL.txt"),encoder=sha(HERE/"inputs.py")))
    print("Espectros preparados",len(fp),flush=True)


if __name__=="__main__":
    build()
