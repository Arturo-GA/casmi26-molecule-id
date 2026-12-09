"""Index measured, differently acylated compounds with the same frozen core."""

from collections import Counter, defaultdict
from hashlib import sha256
import json

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from index import (ADDUCTS, EXP38, HERE, REF, TRAIN, digest, input_snapshot, preprocess,
                   reference_rows, wanted_cores)
from census import inventory
from chemistry import join


def main():
    RDLogger.DisableLog('rdApp.*')
    frozen, parts, demand = input_snapshot()
    wanted_cores(parts,demand)
    _,observed,_,_,_ = inventory()
    descriptions = defaultdict(list)
    for core_index in sorted(set.union(*demand.values())):
        core = parts['cores'][core_index]
        for acyl in sorted(observed[core['domain'],core['smiles']]):
            mol = join(core['smiles'],acyl)
            key = Chem.MolToInchiKey(mol)[:14]
            if not key:
                continue
            mass = Descriptors.ExactMolWt(mol)
            descriptions[key].append(dict(core_index=core_index,neutral=mass,acyl=acyl,acyl_mass=mass-core['mass']))
    groups = defaultdict(dict)
    sources = [(TRAIN,'inchikey14','ms2_mzs','ms2_normalized_intensities',None),
               (REF/'spectra.parquet','inchikey','mzs','intensities','spectrum_id'),
               (REF/'external_reference_spectra/external_delta.parquet','original_inchikey',
                'ms2_mzs','ms2_normalized_intensities','record_id')]
    source_stats = {}
    for source,key_col,mz_col,int_col,id_col in sources:
        stats = Counter()
        for key,adduct,precursor,mz,intensity,receipt in reference_rows(source,key_col,mz_col,int_col,id_col,descriptions):
            stats['exact_connectivity_rows'] += 1
            if not precursor or not np.isfinite(precursor) or not any(
                    abs(precursor-r['neutral']-ADDUCTS[adduct])<=precursor*1e-5 for r in descriptions[key]):
                continue
            m,v = preprocess(mz,intensity,precursor)
            if len(m)<4:
                continue
            signature = sha256(m.astype('float32').tobytes()+v.astype('float32').tobytes()).hexdigest()
            if signature not in groups[key,adduct]:
                groups[key,adduct][signature] = dict(mz=m.tolist(),intensity=v.tolist(),precursor=precursor,
                                                    id=receipt,signature=signature)
                stats['new_profiles'] += 1
        source_stats[source.name] = dict(stats,sha256=digest(source))
        print(source.name,dict(stats),flush=True)
    references = defaultdict(dict)
    for (key,adduct),rows in sorted(groups.items()):
        references[key][adduct] = sorted(rows.values(),key=lambda r:(-len(r['mz']),r['signature']))[:12]
    by_core = defaultdict(list)
    for key, linked in descriptions.items():
        if key in references:
            for row in linked:
                by_core[row['core_index']].append(dict(key=key,acyl=row['acyl'],acyl_mass=row['acyl_mass']))
    out = HERE/'congener_library.json'
    out.write_text(json.dumps(dict(by_core=by_core,references=references),separators=(',',':'),sort_keys=True)+'\n',encoding='utf-8')
    report = dict(exp38_freeze=digest(EXP38/'freeze.json'),parts_sha=frozen['parts_sha'],library_sha=digest(out),
                  protocol=digest(HERE/'CONGENERES.md'),sources=source_stats,requested_reference_products=len(descriptions),
                  measured_reference_products=len(references),measured_core_modules=len(by_core),
                  per_panel={p:dict(requested_modules=len(d),modules_with_library=len(d & by_core.keys()))
                             for p,d in demand.items()})
    (HERE/'congener_receipt.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report['per_panel'],indent=2),flush=True)


if __name__=='__main__':
    main()
