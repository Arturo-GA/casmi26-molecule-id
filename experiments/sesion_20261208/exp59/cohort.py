"""Freeze same-formula training groups, excluding the Enveda-NP retained cohort."""

from collections import Counter
from functools import lru_cache
from hashlib import blake2b, file_digest
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIN = Path(r'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\data\train.parquet')
sys.path[:0] = [str(ROOT/'exp23'), str(ROOT/'exp09/runtime')]
from scaffold_sensitivity import family
from metric_key import metric_key


PROTON = 1.007276466621
TARGET = 400


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def freeze(path, obj):
    payload = (json.dumps(obj, sort_keys=True, indent=2)+'\n').encode('utf8')
    if path.exists():
        if path.read_bytes()!=payload:
            raise ValueError(f'Frozen output changed: {path}')
        return
    temp = path.with_suffix('.partial.json')
    temp.write_bytes(payload)
    temp.replace(path)


def order(value):
    return blake2b(('59:'+value).encode('utf8'),digest_size=12).digest()


def ce(value):
    if isinstance(value,(list,np.ndarray)) and len(value):
        return float(np.median(value))
    return np.nan


def reserve():
    path = ROOT/'exp57/isomer_candidates.json'
    stamp = read(ROOT/'exp57/isomer_freeze.json')
    if digest(path)!=stamp['selection']:
        raise ValueError('Exp57 retained challenge changed')
    held = read(path)
    if len(held)!=210:
        raise ValueError('Expected the fixed 210 retained identities')
    return set(held),{r['truth'] for r in held.values()},{r['scaffold'] for r in held.values()},digest(path)


def headers(parquet):
    fields = ['ingest_lib','inchikey14','normalized_smiles','molecular_formula','adduct','precursor_mz',
              'num_peaks','collision_energy_ev']
    rows = []
    position = 0
    for batch in parquet.iter_batches(batch_size=64000,columns=fields):
        frame = batch.to_pandas()
        frame.index += position
        position += len(frame)
        accept = (frame.ingest_lib.eq('enveda-180') & frame.adduct.eq('[M+H]+') & frame.num_peaks.ge(3) &
                  frame[['inchikey14','normalized_smiles','molecular_formula','precursor_mz']].notna().all(axis=1))
        rows.append(frame.loc[accept])
    return pd.concat(rows)


@lru_cache(maxsize=None)
def structure(s):
    molecule = Chem.MolFromSmiles(s)
    if molecule is None:
        return None
    return dict(key=metric_key(s), scaffold=family(s), formula=rdMolDescriptors.CalcMolFormula(molecule),
                mass=Descriptors.ExactMolWt(molecule), smiles=s)


def select(frame, blocked_raw, blocked_official, blocked_families):
    counts = Counter()
    by_formula = {f:g for f,g in frame.groupby('molecular_formula',sort=False) if g.inchikey14.nunique()>=4}
    result = {}
    picked = []
    for formula in sorted(by_formula,key=order):
        group = by_formula[formula]
        lookup = {key:g for key,g in group.groupby('inchikey14',sort=False)}
        values = []
        used_keys = set()
        for raw in sorted(lookup,key=order):
            if raw in blocked_raw:
                counts['blocked_raw'] += 1
                continue
            acquisitions = lookup[raw]
            precursors = acquisitions['precursor_mz']
            smi = acquisitions['normalized_smiles'].iloc[0]
            info = structure(smi)
            if info is None or not info['key'] or info['formula']!=formula:
                counts['invalid_formula_or_structure'] += 1
                continue
            if info['key'] in blocked_official:
                counts['blocked_official'] += 1
                continue
            if info['scaffold'] in blocked_families:
                counts['blocked_scaffold'] += 1
                continue
            if info['key'] in used_keys:
                counts['duplicate_connectivity'] += 1
                continue
            tolerance = max(.02,info['mass']*25e-6)
            compatible = acquisitions.loc[(precursors-info['mass']-PROTON).abs()<=tolerance].copy()
            if compatible.empty:
                counts['no_compatible_precursor'] += 1
                continue
            compatible['energy'] = compatible.collision_energy_ev.map(ce)
            indices = compatible.sort_values('energy',kind='stable').index.to_numpy()
            if len(indices)==2:
                use = indices.tolist()
            else:
                use = indices[np.unique(np.rint((len(indices)-1)*np.array([.25,.75])).astype(int))].tolist()
            used_keys.add(info['key'])
            values.append(dict(raw=raw, rows=use, **info))
            if len(values)==4:
                break
        if len(values)==4:
            result[formula] = dict(fold=int.from_bytes(order(formula+'fold'),'big')%5,
                                   shuffle_offset=1+int.from_bytes(order(formula+'shuffle'),'big')%3,
                                   candidates=values)
            picked.extend(i for v in values for i in v['rows'])
        else:
            counts['formula_after_exclusion_lt4'] += 1
        if len(result)==TARGET:
            break
    return result,picked,dict(counts),len(by_formula)


def read_peaks(parquet, wanted):
    fields = ['ms2_mzs','ms2_normalized_intensities']
    values = []
    start = 0
    for i in range(parquet.num_row_groups):
        n = parquet.metadata.row_group(i).num_rows
        ids = sorted(row for row in wanted if start<=row<start+n)
        if ids:
            part = parquet.read_row_group(i,columns=fields).take(np.array(ids)-start).to_pandas()
            part.index = ids
            values.append(part)
        start += n
    return pd.concat(values)


def main():
    blocked_raw,blocked_official,blocked_families,checkpoint = reserve()
    parquet = pq.ParquetFile(TRAIN)
    frame = headers(parquet)
    groups,picked,rejected,eligible = select(frame, blocked_raw, blocked_official, blocked_families)
    if len(groups)<350 or len(set(picked))!=len(picked):
        raise ValueError('Insufficient valid cohorts or duplicated acquisitions')
    scans = frame.loc[picked].join(read_peaks(parquet,set(picked)),validate='one_to_one').sort_index()
    scans['energy'] = scans.collision_energy_ev.map(ce)
    scans.to_parquet(HERE/'spectra.parquet')
    freeze(HERE/'groups.json',groups)
    receipt = dict(groups=len(groups),identities=len(groups)*4,spectra=len(scans),
                   raw_eligible=frame.inchikey14.nunique(),initial_formulas_ge4=eligible,
                   heldout=checkpoint,heldout_chemical_families=len(blocked_families),tested_rejections=rejected,
                   fold_sizes=Counter(r['fold'] for r in groups.values()), parquet_bytes=TRAIN.stat().st_size,
                   groups_sha=digest(HERE/'groups.json'),spectra_sha=digest(HERE/'spectra.parquet'),
                   protocol=digest(HERE/'PROTOCOL.md'),code=digest(Path(__file__)))
    freeze(HERE/'cohort.json',receipt)
    print(receipt,flush=True)


if __name__=='__main__':
    main()
