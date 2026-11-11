"""Metadata-only real-close-isomer census. No spectra or reserved outcomes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *
import pandas as pd,pyarrow as pa
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator,rdMolDescriptors
from collections import Counter,defaultdict
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')

def main():
    start=time.monotonic();assert not (HERE/'survey.json').exists()
    paths=[R27/'sources/structures.parquet',R27/'inputs/eligible_rows.parquet',R27/'inputs/structures.json',HERE/'PROTOCOL.txt',Path(__file__)]
    save(HERE/'survey_freeze.json',dict(utc=utc(),sources={str(p):sha(p) for p in paths}))
    source=read(R27/'prepared_manifest.json')
    assert sha(R27/'inputs/eligible_rows.parquet')==source['files']['inputs/eligible_rows.parquet']
    frame=pd.read_parquet(R27/'sources/structures.parquet').drop_duplicates('scorer_key').set_index('scorer_key')
    meta=pd.read_parquet(R27/'inputs/eligible_rows.parquet')
    reps=meta.sort_values('row_id').drop_duplicates('metric_key').set_index('metric_key')
    exposed={s['scaffold'] for s in read(R27/'inputs/structures.json') if s['role'] in ['fit','validation']}
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    available=frame.loc[frame.index.isin(reps.index)&frame.fold_identity.isin([2,3,4])]
    groups=defaultdict(list);excluded=Counter();info={};fingerprints={}
    for key,r in available.iterrows():
        smi=str(reps.loc[key,'normalized_smiles']);m=Chem.MolFromSmiles(smi)
        if m is None or len(Chem.GetMolFrags(m))!=1 or not 3<=m.GetNumAtoms()<=60 or m.GetNumBonds()>75:
            excluded['size_or_structure']+=1;continue
        if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in m.GetAtoms()):
            excluded['charge_radical']+=1;continue
        formula=rdMolDescriptors.CalcMolFormula(m)
        if formula!=str(r.formula):excluded['formula_disagrees']+=1;continue
        scaffold=str(r.scaffold_group);bucket=int(h('split:'+scaffold)[:8],16)%20
        role='fit' if scaffold in exposed or bucket<14 else 'validation' if bucket<17 else 'evaluation'
        info[key]=dict(key=key,smiles=smi,formula=formula,scaffold=scaffold,identity_group=str(r.identity_group),fold=int(r.fold_identity),
            role=role,atoms=m.GetNumAtoms(),elements=sorted({a.GetAtomicNum() for a in m.GetAtoms()}),r28_scaffold_exposed=scaffold in exposed)
        groups[formula,scaffold].append(key)
    tasks=[];pairs=0
    for (formula,scaffold),keys in sorted(groups.items()):
        if len(keys)<2:continue
        for k in keys:
            if k not in fingerprints:fingerprints[k]=gen.GetFingerprint(Chem.MolFromSmiles(info[k]['smiles']))
        for k in keys:
            choices=[]
            for other in keys:
                if other==k or info[other]['identity_group']==info[k]['identity_group']:continue
                t=float(DataStructs.TanimotoSimilarity(fingerprints[k],fingerprints[other]))
                if t>=.65:choices.append(dict(key=other,tanimoto=t))
            if not choices:continue
            choices.sort(key=lambda v:(-v['tanimoto'],h(v['key'])))
            task=dict(info[k],rivals=choices[:8]);tasks.append(task);pairs+=len(choices)
    tasks.sort(key=lambda r:(r['role'],h(r['key'])))
    counts={role:dict(queries=sum(t['role']==role for t in tasks),scaffolds=len({t['scaffold'] for t in tasks if t['role']==role}),
        rare_queries=sum(t['role']==role and bool({5,14,15,34,53}&set(t['elements'])) for t in tasks),
        rare_elements={str(z):sum(t['role']==role and z in t['elements'] for t in tasks) for z in [5,14,15,34,53]}) for role in ['fit','validation','evaluation']}
    for a,b in [('fit','validation'),('fit','evaluation'),('validation','evaluation')]:
        assert not {t['scaffold'] for t in tasks if t['role']==a}&{t['scaffold'] for t in tasks if t['role']==b}
    for t in tasks:
        assert t['fold'] in [2,3,4]
        assert all(info[r['key']]['role']==t['role'] for r in t['rivals'])
        if t['role']!='fit':assert not t['r28_scaffold_exposed']
    selected={t['key'] for t in tasks}
    selected_rows=meta[meta.metric_key.isin(selected)].copy()
    assert len(selected_rows)==3*len(selected)
    (HERE/'inputs').mkdir(exist_ok=True)
    selected_rows.to_parquet(HERE/'inputs/selected_rows.parquet',index=False)
    save(HERE/'inputs/tasks.json',tasks)
    save(HERE/'inputs/all_eligible_structures.json',list(info.values()))
    report=dict(status='PASS_METADATA_CENSUS' if counts['fit']['queries']>=200 and counts['evaluation']['queries']>=50 else 'INSUFFICIENT_HARD_DATA',
        utc=utc(),seconds=time.monotonic()-start,eligible_three_energy_fold234=len(available),supported=len(info),exclusions=dict(excluded),
        directed_close_pairs=pairs,counts=counts,selected_spectral_rows=len(selected_rows),spectra_read=False,confirmation_reserved_read=False,
        files={str(p.relative_to(HERE)):sha(p) for p in (HERE/'inputs').iterdir() if p.is_file()})
    save(HERE/'survey.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
