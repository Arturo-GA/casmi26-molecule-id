"""Select structures and spectral row IDs without reading mass spectra."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import pandas as pd,pyarrow as pa
from rdkit import Chem,RDLogger
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
def supported(smi):
    m=Chem.MolFromSmiles(smi)
    return m is not None and len(Chem.GetMolFrags(m))==1 and 3<=m.GetNumAtoms()<=60 and m.GetNumBonds()<=75 and not any(a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in m.GetAtoms())
def main():
    assert not (HERE/'selection_manifest.json').exists();start=time.monotonic()
    save(HERE/'protocol_freeze.json',dict(utc=utc(),protocol_sha256=sha(HERE/'PROTOCOL.txt'),select_sha256=sha(Path(__file__))))
    holdout=read(HERE/'inputs/eligible_holdout.json');rows=pd.read_parquet(HERE/'inputs/eligible_rows.parquet')
    f=pd.read_parquet(HERE/'sources/structures.parquet');by=f.drop_duplicates('scorer_key').set_index('scorer_key')
    npgroups=set(f.loc[f.libs.astype(str).str.contains('enveda-np-examples'),'identity_group'])
    panels={}
    for fold,name in [(1,'development'),(0,'confirmation_reserved')]:
        pool=[x for x in holdout if x['fold']==fold and x['siblings']];pool.sort(key=lambda x:h(x['key']))
        strata=[('close',lambda x:x['close_scaffold_reference'],96),
                 ('shared_scaffold',lambda x:x['same_scaffold_reference'] and not x['close_scaffold_reference'],96),
                 ('same_formula',lambda x:not x['same_scaffold_reference'],64)]
        panel=[]
        for label,predicate,n in strata:
            chosen=[p for p in pool if predicate(p)][:n];assert len(chosen)==n,(fold,label,len(chosen),n)
            for p in chosen:
                candidates=sorted([p['key']]+[s['key'] for s in p['siblings']],key=h)
                panel.append(dict(p,stratum=label,candidate_keys=candidates))
        panels[name]=panel
        save(HERE/'inputs'/f'{name}.json',panel)
    reps=rows.sort_values('row_id').drop_duplicates('metric_key').set_index('metric_key')
    fit=[];validation=[]
    for key in sorted(reps.index,key=h):
        meta=by.loc[key]
        if int(meta.fold_identity) not in (2,3,4) or meta.identity_group in npgroups:continue
        smi=str(reps.loc[key,'normalized_smiles'])
        if not supported(smi):continue
        isval=int(h('inner:'+str(meta.scaffold_group))[:8],16)%5==0
        target=validation if isval else fit;limit=1024 if isval else 8192
        if len(target)<limit:target.append(key)
        if len(fit)==8192 and len(validation)==1024:break
    assert len(fit)==8192 and len(validation)==1024
    assert not set(by.loc[fit,'scaffold_group'])&set(by.loc[validation,'scaffold_group'])
    dev=panels['development'];evalkeys={k for p in dev for k in p['candidate_keys']}
    # Confirmation receives metadata only. Its spectra are not exported here.
    keys=sorted(set(fit)|set(validation)|evalkeys,key=h);structures=[]
    for key in keys:
        meta=by.loc[key];smi=str(reps.loc[key,'normalized_smiles']) if key in reps.index else str(meta.smiles)
        assert supported(smi)
        role='fit' if key in fit else 'validation' if key in validation else 'candidate'
        structures.append(dict(key=key,smiles=smi,formula=str(meta.formula),scaffold=str(meta.scaffold_group),identity_group=str(meta.identity_group),
            fold=int(meta.fold_identity),role=role))
    spectra_keys=set(fit)|set(validation)|{p['key'] for p in dev}
    selected=rows[rows.metric_key.isin(spectra_keys)].copy();assert set(selected.metric_key)==spectra_keys
    assert all(selected.groupby('metric_key').ce_key.nunique()==3)
    selected[['row_id','metric_key','normalized_smiles','ce_key','precursor_mz','instrument_type','adduct']].to_parquet(HERE/'inputs/selected_spectral_rows.parquet',index=False)
    save(HERE/'inputs/structures.json',structures)
    summary=dict(fit_identities=len(fit),internal_validation_identities=len(validation),development_queries=len(dev),confirmation_reserved=256,
                 structures_with_candidates=len(structures),spectra_export_planned=len(selected),fit_folds=[2,3,4],development_fold=1,confirmation_fold=0)
    save(HERE/'selection_manifest.json',dict(status='SELECTED_BEFORE_SPECTRAL_LABELS',utc=utc(),seconds=time.monotonic()-start,summary=summary,
        files={n:sha(HERE/n) for n in ['PROTOCOL.txt','protocol_freeze.json','inputs/structures.json','inputs/selected_spectral_rows.parquet',
            'inputs/development.json','inputs/confirmation_reserved.json']},R21_R22_reserved_labels_read=False))
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
