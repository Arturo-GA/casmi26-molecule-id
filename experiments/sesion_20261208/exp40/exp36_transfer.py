"""Apply the frozen Exp36 rule to the new blind measured-standard panel on CPU."""

from collections import Counter
import sys

import pandas as pd
from rdkit import Chem

from measured import HERE, ROOT, digest, read, structure, write

EXP36=ROOT/'exp36'
sys.path.insert(0,str(EXP36))
from generate import join, split_smiles
from rank import matching_parts, predict, views


def blind():
    panel=HERE/'blind/casmi_blind_panel.parquet'
    panel_manifest=read(HERE/'panel_manifest.json')
    if not panel_manifest['copy_audit_sha256'] or panel_manifest['blind']['sha256']!=digest(panel):
        raise ValueError('Use the final copy-audited panel')
    old=read(EXP36/'freeze.json')
    for key,name in (('library','library.json'),('protocol','PROTOCOL.md'),('rank','rank.py'),('generate','generate.py')):
        if old[key]!=digest(EXP36/name):
            raise ValueError(f'Frozen Exp36 file changed: {name}')
    collection=read(EXP36/'library.json')
    get=matching_parts(collection)
    data={mid:views(rows) for mid,rows in pd.read_parquet(panel).groupby('molecule_id')}
    trace={}
    for mid,(mass,view) in data.items():
        pairs=get(mass)
        available=[other for other,(m,v) in data.items() if other!=mid and mass is not None and m is not None
                   and set(view)==set(v) and abs(mass-m)>.03]
        donor=min(available,key=lambda other:(abs(mass-data[other][0]),other)) if available else None
        trace[mid]=dict(mass=mass,pairs=len(pairs),donor_id=donor,real=predict(pairs,view,True),
                        donor=predict(pairs,data[donor][1],True) if donor else None,
                        mass_only=predict(pairs,{},False))
    path=HERE/'exp36_blind.json'
    write(path,trace)
    write(HERE/'exp36_blind_freeze.json',dict(query_sha256=digest(panel),panel_sha256=digest(HERE/'panel_manifest.json'),
          prior_library_sha256=old['library'],predictions_sha256=digest(path),code_sha256=digest(HERE/'exp36_transfer.py')))


def evaluate():
    stamp=read(HERE/'exp36_blind_freeze.json')
    path=HERE/'exp36_blind.json'
    if stamp['predictions_sha256']!=digest(path) or stamp['panel_sha256']!=digest(HERE/'panel_manifest.json'):
        raise ValueError('Blind package changed')
    labels=HERE/'labels.json'
    if digest(labels)!=read(HERE/'panel_manifest.json')['labels_sha256']:
        raise ValueError('Label hash differs')
    data=read(path)
    get=matching_parts(read(EXP36/'library.json'))
    counts=Counter()
    details=[]
    for gold in read(labels):
        mid=gold['molecule_id']
        query=data[mid]
        key=gold['truth_metric_key']
        core=split_smiles(Chem.MolToSmiles(Chem.MolFromSmiles(gold['smiles'])))
        pairs=get(query['mass'])
        relevant=[r for r in pairs if core and r[:2]==core[:2] and structure(join(r[0],r[1]))[1]==key]
        counts['identities']+=1
        counts['in_target_flavone_or_flavanone_core']+=core is not None
        counts['truth_connectivity_generated']+=bool(relevant)
        counts['truth_novel_connectivity_generated']+=any(not p[6] for p in relevant)
        outcomes={}
        for arm in ('real','donor','mass_only'):
            proposal=query[arm]
            exact=proposal is not None and structure(proposal['smiles'])[1]==key
            counts[f'{arm}_proposals']+=proposal is not None
            counts[f'{arm}_exact']+=exact
            outcomes[arm]=exact
        details.append(dict(molecule_id=mid,name=gold['name'],core_in_scope=core is not None,
                            truth_generated=bool(relevant),candidate_pairs=len(pairs),exact=outcomes))
    write(HERE/'exp36_evaluation.json',dict(counts=counts,details=details,baseline_replay_available=False,
          sealed_predictions_sha256=stamp['predictions_sha256']))
    print(counts,flush=True)


if __name__=='__main__':
    {'predict':blind,'score':evaluate}[sys.argv[1]]()
