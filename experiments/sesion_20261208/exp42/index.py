"""Index experimental spectra of exact deacylated cores demanded by frozen Exp38 paths."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP38 = ROOT/'exp38'
sys.path.insert(0,str(EXP38))
from census import PANELS, PROTON, digest


TRAIN = Path.home()/'Documents/Codex/Proyectos/casmi26-molecule-id/data/train.parquet'
REF = ROOT/'baseline/replay_reference_census'
DUMMY = Chem.MolFromSmarts('[#0]')
ATOMIC_H = Chem.GetPeriodicTable().GetMostCommonIsotopeMass(1)
ADDUCTS = {'[M+H]+':PROTON,'[M-H]-':-PROTON}


@lru_cache(None)
def cap(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    mol = Chem.DeleteSubstructs(molecule, DUMMY)
    Chem.SanitizeMol(mol)
    return Chem.MolToInchiKey(mol)[:14], Descriptors.ExactMolWt(mol), Chem.MolToSmiles(mol)


def input_snapshot():
    frozen = json.loads((EXP38/'freeze.json').read_bytes())
    parts_path = EXP38/'parts.json'
    assert digest(parts_path) == frozen['parts_sha']
    parts = json.loads(parts_path.read_bytes())
    demand = defaultdict(set)
    for panel, folder in PANELS.items():
        path = EXP38/f'{panel}_blind.jsonl'
        assert digest(path) == frozen['panels'][panel]['proposals_sha']
        blind = folder/'blind/casmi_blind_panel.parquet'
        assert digest(blind) == frozen['panels'][panel]['blind_sha']
        for line in path.read_bytes().splitlines():
            row = json.loads(line)
            demand[panel].update(core for core,_,real,_ in row['paths'] if real>0)
    return frozen, parts, demand


def wanted_cores(parts, demand):
    requested = {}
    for index in sorted(set.union(*demand.values())):
        record = parts['cores'][index]
        key, mass, smiles = cap(record['smiles'])
        if not key or abs(mass - record['mass'] - ATOMIC_H) > 1e-6:
            raise ValueError(f'Unexpected deacylated core mass or connectivity: {index}')
        requested[index] = dict(key=key,mass=mass,smiles=smiles)
    return requested


def reference_rows(path, key_col, mz_col, intensity_col, id_col, requested):
    handle = pq.ParquetFile(path)
    keys = pa.array(sorted(requested),type=pa.string())
    read = ['adduct','precursor_mz',mz_col,intensity_col]
    if id_col:
        read.append(id_col)
    if 'is_casmi_subset' in handle.schema_arrow.names:
        read.append('is_casmi_subset')
    for block in range(handle.num_row_groups):
        slim = handle.read_row_group(block,columns=[key_col,'adduct'])
        short = pc.utf8_slice_codeunits(slim[key_col],0,14)
        good = pc.and_(pc.is_in(short,value_set=keys),
                       pc.is_in(slim['adduct'],value_set=pa.array(list(ADDUCTS),type=pa.string())))
        indices = pc.indices_nonzero(good)
        if not len(indices):
            continue
        window = handle.read_row_group(block,columns=read).take(indices).to_pylist()
        observed_keys = short.take(indices).to_pylist()
        for ix,key,row in zip(indices.to_pylist(),observed_keys,window,strict=True):
            if row.get('is_casmi_subset'):
                continue
            identifier = row[id_col] if id_col else f'{block}/{ix}'
            yield key, row['adduct'], row['precursor_mz'], row[mz_col], row[intensity_col], f'{path.name}/{identifier}'


def preprocess(mz, intensity, precursor):
    m = np.asarray(mz,dtype=np.float64)
    v = np.asarray(intensity,dtype=np.float64)
    valid = np.isfinite(m)&np.isfinite(v)&(m>=45)&(m<precursor-.05)&(v>0)
    m,v = m[valid],v[valid]
    if not len(v):
        return m,v
    v /= v.max()
    order = np.argsort(-v,kind='stable')[:80]
    order = order[v[order]>=.01]
    order = order[np.argsort(m[order],kind='stable')]
    return m[order],v[order]


def main():
    RDLogger.DisableLog('rdApp.*')
    upstream, parts, demand = input_snapshot()
    cores = wanted_cores(parts,demand)
    requested = defaultdict(set)
    for core in cores.values():
        requested[core['key']].add(core['mass'])
    profile_groups = defaultdict(dict)
    sources = [(TRAIN,'inchikey14','ms2_mzs','ms2_normalized_intensities',None),
               (REF/'spectra.parquet','inchikey','mzs','intensities','spectrum_id'),
               (REF/'external_reference_spectra/external_delta.parquet','original_inchikey',
                'ms2_mzs','ms2_normalized_intensities','record_id')]
    source_stats = {}
    for source, key_col, mz_col, int_col, id_col in sources:
        counts = Counter()
        for key,adduct,mass,mz,intensity,receipt in reference_rows(source,key_col,mz_col,int_col,id_col,requested):
            counts['exact_connectivity_rows'] += 1
            if not mass or not np.isfinite(mass) or not any(abs(mass-x-ADDUCTS[adduct]) <= mass*1e-5 for x in requested[key]):
                continue
            m,v = preprocess(mz,intensity,mass)
            if len(m)<4:
                continue
            counts['eligible_profiles'] += 1
            signature = sha256(m.astype('float32').tobytes()+v.astype('float32').tobytes()).hexdigest()
            profiles = profile_groups[key,adduct]
            if signature not in profiles:
                profiles[signature] = dict(mz=m.tolist(),intensity=v.tolist(),precursor=mass,id=receipt,signature=signature)
                counts['new_profiles'] += 1
        source_stats[source.name] = dict(counts,sha256=digest(source))
        print(source.name,dict(counts),flush=True)
    library = defaultdict(dict)
    for (key,adduct),spectra in sorted(profile_groups.items()):
        library[key][adduct] = sorted(spectra.values(),key=lambda r:(-len(r['mz']),r['signature']))[:12]
    out = HERE/'library.json'
    out.write_text(json.dumps(dict(cores=cores,library=library),separators=(',',':'),sort_keys=True)+'\n',encoding='utf-8')
    report = dict(exp38_freeze=digest(EXP38/'freeze.json'),parts_sha=upstream['parts_sha'],library_sha=digest(out),
                  protocol=digest(HERE/'PROTOCOL.md'),sources=source_stats, requested_modules=len(cores),
                  requested_connectivities=len(requested),library_connectivities=len(library),
                  per_panel={p:dict(requested_modules=len(d),modules_with_library=sum(cores[i]['key'] in library for i in d))
                             for p,d in demand.items()})
    (HERE/'index_receipt.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report['per_panel'],indent=2),flush=True)


if __name__=='__main__':
    main()
