"""Apply frozen R85 to a CASMI-format spectra parquet and a V589 ranking CSV in this workspace."""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from common import CACHE, HERE, read, sha
from compare import ADDUCT_MASS, identity
from controls_compare import endpoints
from experiment import choose, predictions
from features import condition_pair, fingerprint
from measurements import features_for
from policy import apply_action
from protected import decision, exact_mass, model
from shortlists import normalized_readouts, projected, queries

INPUT_COLUMNS = {"molecule_id","spectrum_id","ms2_mzs","ms2_normalized_intensities","base_peak_intensity",
                 "adduct","ionization_mode","instrument_type","precursor_mz","collision_energy_orig",
                 "collision_energy_ev","collision_energy_orig_units"}


def catalog_candidates(masses):
    sys.path.append(str(HERE.parent / "r79_v589_candidate_audit"))
    from audit import identities, load_pool
    data = load_pool()
    data = data[((data.src.to_numpy() & 2) != 0) | data.pubchem_cid.gt(0)]
    _, key_of = identities()
    groups = {}
    for q, mass in masses.items():
        lo = data.mass.searchsorted(mass * (1 - 1e-5))
        hi = data.mass.searchsorted(mass * (1 + 1e-5), side="right")
        window = data.iloc[lo:hi].sort_values(["pop","pid"], ascending=[False,True])
        items, seen = [], set()
        for smi in window.smiles:
            key = key_of(smi)
            if key and key not in seen and fingerprint(smi) is not None:
                items.append((smi,key))
                seen.add(key)
            if len(items) == 256:
                break
        groups[q] = items
    return groups


def proposals(scans, base):
    pairs = {q:p for q,obs in scans.items() if (p := condition_pair(obs)) is not None}
    masses = {q:p[0]-ADDUCT_MASS["[M+H]+"] for q,p in pairs.items()}
    rows = {q:dict(n=len(seq), smiles=seq, keys=list(map(identity,seq)), eligible=False)
            for q,seq in base.items()}
    if not pairs:
        return rows
    pool = catalog_candidates(masses)
    active = [q for q in pairs if pool[q] and np.isfinite(exact_mass(base[q][0])) and
              abs(exact_mass(base[q][0]) - masses[q]) <= max(.003, 15e-6*masses[q])]
    structures = {s for q in active for s,_ in pool[q]}
    structures.update(s for q in active for s in base[q] if fingerprint(s) is not None)
    ordered = sorted(structures)
    index = {s:i for i,s in enumerate(ordered)}
    weights,_ = model()
    factors = normalized_readouts(ordered,weights)
    for q in active:
        if base[q][0] not in index:
            continue
        scans_at_energies = endpoints(scans[q])
        items,keys = zip(*pool[q])
        outer = projected(factors,[index[s] for s in items],weights,scans_at_energies)
        usable = [i for i,s in enumerate(base[q]) if s in index]
        inner = projected(factors,[index[base[q][i]] for i in usable],weights,scans_at_energies)
        idx = decision(inner,outer,keys,set(rows[q]["keys"]))
        if idx is None:
            continue
        assert identity(items[idx]) == keys[idx]
        n = len(base[q])
        values = np.full((n+1,2),np.nan)
        values[usable] = inner
        values[n] = outer[idx]
        rows[q] = dict(n=n,smiles=base[q]+[items[idx]],keys=rows[q]["keys"]+[keys[idx]],
                       eligible=True,score40_60=values.tolist())
    return rows


def predict_files(spectra_path, baseline_path, output_path, mode):
    if mode not in ("adaptive","same-slot"):
        raise ValueError("Modo desconocido")
    if output_path.resolve() in (spectra_path.resolve(),baseline_path.resolve()):
        raise ValueError("El archivo de salida debe tener su propia ruta")
    if set(pq.read_schema(spectra_path).names) != INPUT_COLUMNS:
        raise ValueError("Se requieren las 12 columnas espectrales del test de CASMI")
    frame = pd.read_csv(baseline_path,dtype=str,keep_default_na=False)
    if list(frame.columns) != ["molecule_id","smiles"] or not frame.molecule_id.is_unique:
        raise ValueError("El ranking necesita una fila por molecule_id y la columna smiles")
    base = {q:[s.strip() for s in seq.split(";") if s.strip()] for q,seq in
            frame[["molecule_id","smiles"]].itertuples(index=False,name=None)}
    scans = queries(spectra_path)
    if set(base) != set(scans) or any(not 1 <= len(v) <= 25 for v in base.values()):
        raise ValueError("Las consultas y el ranking deben coincidir y contener entre una y 25 candidatas")
    frozen = read(HERE/"model_lock.json")
    spec = read(HERE/"decision_freeze.json")
    if sha(CACHE/"confidence.joblib") != frozen["model"] or any(sha(HERE/f) != spec["files"][f] for f in
            ("policy.py","measurements.py","experiment.py","shortlists.py")):
        raise ValueError("Los archivos de la decisión no corresponden a los pesos congelados")
    cases = proposals(scans,base)
    learner = joblib.load(CACHE/"confidence.joblib")
    probabilities = predictions(learner,features_for(cases,scans))
    changed = 0
    for i,q in enumerate(frame.molecule_id):
        case = cases[q]
        action = choose("full",case,probabilities.get(q),frozen["parameters"]["full"])
        if action is None:
            continue
        k,j = action
        if mode == "same-slot":
            k = j
        new = apply_action(base[q],case["smiles"][-1],(k,j))
        assert new[0] == base[q][0] and len(new) <= 25
        frame.at[i,"smiles"] = ";".join(new)
        changed += 1
    output_path.parent.mkdir(parents=True,exist_ok=True)
    tmp = output_path.with_name(output_path.name + f".{os.getpid()}.partial")
    frame.to_csv(tmp,index=False,lineterminator="\n")
    os.replace(tmp,output_path)
    return dict(queries=len(base),eligible=sum(r["eligible"] for r in cases.values()),changed=changed,
                mode=mode,baseline=sha(baseline_path),predictions=sha(output_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectra", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("adaptive","same-slot"), default="adaptive")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(predict_files(args.spectra,args.baseline,args.output,args.mode)),flush=True)
