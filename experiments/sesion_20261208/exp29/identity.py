"""Recheck canonical identities and summarize chemotypes without looking at predictions."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from extract import HERE, ROOT, digest, read, write

sys.path.insert(0, str(ROOT/'exp03/panel'))
from build import heavy_formula, reference_census, train_census


def census():
    freeze = HERE/'selection_freeze.json'
    rows = [r for r in read(freeze)['records'] if not r['exclusion']]
    formulas, grouped = defaultdict(set), defaultdict(list)
    for r in rows:
        key = r['truth_metric_key']
        formula = heavy_formula(Chem.MolFromSmiles(r['smiles']))
        formulas[formula].add(key)
        grouped[key].append(('MFSA', r, {}, r['query_raw_key']))
    train, train_stats = train_census(formulas, grouped)
    library, files = reference_census(formulas)
    prior = {name: {r['truth_metric_key'] for r in read(ROOT/path)} for name,path in
             {'rypar':'exp03/panel/labels.json','ciead':'exp03/panel/ciead/labels.json',
              'myco':'exp07/myco_panel/labels.json','mfsa0':'exp18/mfsa_panel/labels.json'}.items()}
    matched={key:dict(train=key in train, reference_rows=dict(library.get(key,{})),
                      earlier_panels=sorted(name for name,keys in prior.items() if key in keys))
             for key in sorted(grouped)}
    output=dict(selection_sha256=digest(freeze),train_stats=train_stats,reference_input_sha256=files,identity=matched)
    write(HERE/'identity_audit.json',output)
    print('Confirmed matches:', {key:val for key,val in matched.items() if any(val.values())},flush=True)


def chemotypes(labels):
    if not labels:
        return {}
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    previous = []
    for name,path in {'Rypar':'exp03/panel/labels.json','CIeaD':'exp03/panel/ciead/labels.json',
                      'Myco':'exp07/myco_panel/labels.json','MFSA anterior':'exp18/mfsa_panel/labels.json'}.items():
        for row in read(ROOT/path):
            s=row.get('smiles') or row.get('truth_smiles')
            if s:
                mol=Chem.MolFromSmiles(s)
                if mol is not None:
                    previous.append((name,row.get('source_sample_id',row['molecule_id']),fp.GetFingerprint(mol)))
    molecules=[Chem.MolFromSmiles(r['smiles']) for r in labels]
    scaffolds=Counter(MurckoScaffold.MurckoScaffoldSmiles(mol=m,includeChirality=False) for m in molecules)
    fingerprints=[fp.GetFingerprint(m) for m in molecules]
    pairwise=[]
    nearest=[]
    exact_bits=[]
    for i,binary in enumerate(fingerprints):
        within=DataStructs.BulkTanimotoSimilarity(binary,fingerprints[:i])
        pairwise.extend(within)
        query=labels[i]['source_sample_id']
        exact_bits.extend((query,'MFSA nuevo',labels[j]['source_sample_id'])
                          for j,similarity in enumerate(within) if similarity==1)
        if previous:
            earlier=DataStructs.BulkTanimotoSimilarity(binary,[item[2] for item in previous])
            nearest.append(max(earlier))
            exact_bits.extend((query,name,identifier) for (name,identifier,_),similarity in zip(previous,earlier,strict=True)
                              if similarity==1)
    def quantiles(values):
        return np.quantile(values,[0,.25,.5,.75,1]).tolist() if values else None
    return dict(diagnostic='Morgan radius 2, 2048 bits, without chirality; non-generic Bemis–Murcko scaffolds',
                categories=dict(Counter(r['category'] for r in labels)), unique_scaffolds=len(scaffolds),
                largest_scaffold_sizes=sorted(scaffolds.values(),reverse=True)[:10],
                within_panel_tanimoto_quantiles=quantiles(pairwise),
                nearest_earlier_panel_tanimoto_quantiles=quantiles(nearest),
                connectivity_distinct_equal_fingerprint_pairs=exact_bits)


if __name__=='__main__':
    census()
