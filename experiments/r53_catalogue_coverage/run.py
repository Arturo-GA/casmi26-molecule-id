import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import sys,time,json,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/r49_tims_public_reliability'))
from r49_common import read,save,sha,utc,loadz,disk
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key
sys.path.insert(0,str(HERE))
from retrieve import retrieve
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from rdkit import Chem,RDLogger
from rdkit.Chem import rdMolDescriptors
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
R10=ROOT/'experiments/r10_r8_confirmation_0479_gpu'
R35=ROOT/'experiments/r35_open_retrieval';R37=ROOT/'experiments/r37_strong_base_transfer'

def support(m):
    if m is None:return 'parse_failure'
    if len(Chem.GetMolFrags(m))!=1:return 'multiple_components'
    if Chem.GetFormalCharge(m)!=0 or any(a.GetNumRadicalElectrons() for a in m.GetAtoms()):return 'charge_or_radical'
    if not 3<=m.GetNumHeavyAtoms()<=100:return 'heavy_atoms_outside_3_100'
    zs={a.GetAtomicNum() for a in m.GetAtoms()}
    if 6 not in zs or not zs<={1,5,6,7,8,9,14,15,16,17,34,35,53}:return 'outside_organic_elements'
    return 'supported'

def main():
    start=time.monotonic();assert not (HERE/'RESULTS.json').exists(),'Never restart a completed experiment'
    assert not (HERE/'launch_receipt.json').exists(),'Reconcile previous launch before any continuation'
    save(HERE/'launch_receipt.json',dict(experiment='R53',pid=os.getpid(),utc=utc(),cpu_threads=1,gpu=False))
    save(HERE/'state.json',dict(experiment='R53',stage='RUNNING',active_process=True,pid=os.getpid(),updated_utc=utc(),free_disk_gib=disk()))
    cp=ROOT/'experiments/research_cycle_20261104.json';c=read(cp)
    c.update(current_experiment='R53',active_state='experiments/r53_catalogue_coverage/state.json',active_process=True,updated_utc=utc(),next_action='AUDIT_CATALOGUE_COVERAGE')
    assert not any(x['id']=='R53' for x in c['experiments'])
    c['experiments'].append(dict(id='R53',stage='RUNNING',eta_minutes=[10,20],purpose='Catalogue coverage, observed-mass retrieval and canonical-identity audit'))
    c['last_kaggle_reconciliation']=dict(recorded_utc=utc(),method='Live authenticated CLI just before R53',latest_refs=[dict(ref=57965262,status='COMPLETE',public_score=.480),dict(ref=57962347,status='COMPLETE',public_score=.479)],new_submissions=False,pending_submissions=False)
    save(cp,c)
    inputs=[HERE/'PROTOCOL.txt',HERE/'run.py',HERE/'retrieve.py',HERE/'audit.py',
        R35/'catalogue/representations.parquet',R35/'catalogue/manifest.json',R35/'catalogue.py',R35/'retrieval.py',
        R37/'inputs/candidate_pools.json',R37/'inputs/spectra.npz',R37/'inputs/representations.parquet',
        R10/'output/r10_baseline_0479.csv',R10/'output/r10_candidate_context.json',R10/'output/neural_candidate_features.parquet',
        R10/'post_run_candidate_keys.json',R10/'public_adapter.py',R10/'upload/labels.json',
        ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',ROOT/'data/external/coconut/coconut_structures.parquet']
    pins={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in inputs}
    save(HERE/'INPUT_FREEZE.json',dict(utc=utc(),files=pins,sealed_reserves_opened=False,diagnostic_only=True))
    cat=pd.read_parquet(R35/'catalogue/representations.parquet')
    assert sha(R35/'catalogue/representations.parquet')==read(R35/'catalogue/manifest.json')['files']['representations.parquet']
    pools=read(R37/'inputs/candidate_pools.json');spectra=loadz(R37/'inputs/spectra.npz');n=len(pools)
    assert n==512
    windows=retrieve(cat,spectra,HERE/'retrieval',n)
    save(HERE/'RETRIEVAL_FREEZE.json',dict(utc=utc(),answer_join_performed=False,queries=n,source='R35 admitted public train+COCONUT',files={str(p.relative_to(HERE)):sha(p) for p in windows.values()}))
    print('Observed mass windows frozen before answer join',flush=True)
    # Answers below are used strictly for descriptive diagnostics, never retrieval.
    labels={x['molecule_id']:x for x in read(R10/'upload/labels.json')}
    keycache=read(R10/'post_run_candidate_keys.json')
    baseline=pd.read_csv(R10/'output/r10_baseline_0479.csv').set_index('molecule_id')
    feature=pd.read_parquet(R10/'output/neural_candidate_features.parquet')
    targets={x['key'] for x in labels.values()};matches=cat.loc[cat.key.isin(targets)]
    matched={str(k):g for k,g in matches.groupby('key')}
    train=pd.read_parquet(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',columns=['metric_key'])
    raw_train_keys=set(train.metric_key)
    coco=pd.read_parquet(ROOT/'data/external/coconut/coconut_structures.parquet',columns=['canonical_smiles','inchikey'])
    plain={}
    for mid,l in labels.items():
        m=Chem.MolFromSmiles(l['smiles']);assert m is not None
        assert metric_key(l['smiles'])==l['key']
        plain[mid]=Chem.MolToInchiKey(m).split('-')[0]
    direct=coco.loc[coco.inchikey.str[:14].isin(set(plain.values())|targets)].copy()
    direct['metric_key']=[metric_key(str(s)) for s in direct.canonical_smiles]
    direct['support']=[support(Chem.MolFromSmiles(str(s))) for s in direct.canonical_smiles]
    direct.to_parquet(HERE/'raw_coconut_direct_matches.parquet',index=False)
    wr={ppm:loadz(p) for ppm,p in windows.items()};rows=[]
    for q,pool in enumerate(pools):
        mid=pool['molecule_id'];l=labels[mid];k=l['key'];identities=pool['identities'];keys=[x['key'] for x in identities]
        actual=[keycache[s] for s in baseline.loc[mid,'smiles'].split(';')]
        assert len(actual)==25 and len(set(actual))==25 and keys[:25]==actual
        rank=actual.index(k)+1 if k in actual else 0
        pool_rank=keys.index(k)+1 if k in keys else 0
        m=Chem.MolFromSmiles(l['smiles']);mass=float(rdMolDescriptors.CalcExactMolWt(m));formula=rdMolDescriptors.CalcMolFormula(m)
        assert abs(mass-float(l['mass']))<1e-4
        take=np.flatnonzero(spectra['query']==q);nm=spectra['neutral'][take];pre=spectra['precursor'][take]
        truth_ppm=float(np.min(abs(mass-nm)/pre*1e6))
        group=matched.get(k);source=0;cat_ppm=None;cat_masses=[]
        if group is not None:
            source=int(np.bitwise_or.reduce(group.source.to_numpy(dtype=np.int64)))
            cat_masses=group.mass.to_numpy(dtype=float).tolist()
            cat_ppm=float(np.min(abs(np.asarray(cat_masses)[:,None]-nm[None,:])/pre[None,:]*1e6))
        rec=dict(molecule_id=mid,historical_split=l['split'],key=k,formula=formula,scaffold=l['scaffold'],baseline_rank=rank,
            expanded_pool_rank=pool_rank,pool_size=len(keys),pool_answer_supported=bool(identities[pool_rank-1]['supported']) if pool_rank else False,
            in_catalogue=group is not None,catalogue_source=source,catalogue_representations=0 if group is None else len(group),
            catalogue_min_ppm=cat_ppm,truth_min_ppm=truth_ppm,truth_support=support(m),
            raw_train_key_present=k in raw_train_keys,raw_coconut_direct_matches=int((direct.metric_key==k).sum()),
            raw_coconut_rejected_matches=int(((direct.metric_key==k)&(direct.support!='supported')).sum()),
            same_formula_pool=sum(x['formula']==formula and x['key']!=k for x in identities),
            protected=bool(pool['protected']),library_max=float(pool['library_max']))
        for ppm,z in wr.items():
            ix=z['indices'][int(z['offsets'][q]):int(z['offsets'][q+1])]
            window_keys=set(cat.key.iloc[ix]);hit=k in window_keys
            assert hit==bool(cat_ppm is not None and cat_ppm<=ppm+1e-7)
            rec[f'window_{ppm}_representations']=len(ix);rec[f'window_{ppm}_identities']=len(window_keys);rec[f'window_{ppm}_hit']=hit
        f=feature[(feature.molecule_id==mid)&(feature.metric_key==k)]
        for col in ('main_rank','prefusion_rank','engine2_rank','pubchem_rank'):
            vals=f[col].to_numpy(dtype=int);rec['public_'+col]=int(np.min(vals[vals>0])) if np.any(vals>0) else 0
        if rank==1:category='01_correct_first'
        elif rank:category='02_rerank_within_25'
        elif pool_rank:category='03_expand_existing_context'
        elif rec['window_20_hit']:category='04_retrieve_from_full_catalogue_window'
        elif group is not None:category='05_catalogue_mass_window_miss'
        else:category='06_outside_admitted_catalogue'
        rec['bottleneck']=category;rows.append(rec)
        if (q+1)%128==0:print('Audit queries',q+1,flush=True)
    frame=pd.DataFrame(rows);frame.to_parquet(HERE/'per_query.parquet',index=False)
    def summarize(df):
        return dict(queries=len(df),top1=int((df.baseline_rank==1).sum()),top25=int((df.baseline_rank>0).sum()),
            expanded_pool=int((df.expanded_pool_rank>0).sum()),admitted_catalogue=int(df.in_catalogue.sum()),
            train_catalogue=int(((df.catalogue_source&1)!=0).sum()),coconut_catalogue=int(((df.catalogue_source&2)!=0).sum()),
            catalogue_windows={str(p):int(df[f'window_{p}_hit'].sum()) for p in (10,20,30)},
            window20_identity_count=dict(min=int(df.window_20_identities.min()),median=float(df.window_20_identities.median()),max=int(df.window_20_identities.max())),
            added_to_public25_by_full_window=int(((df.baseline_rank==0)&df.window_20_hit).sum()),
            added_to_expanded_context_by_full_window=int(((df.expanded_pool_rank==0)&df.window_20_hit).sum()),
            categories={str(k):int(v) for k,v in df.bottleneck.value_counts().sort_index().items()},
            truth_support={str(k):int(v) for k,v in df.truth_support.value_counts().items()},
            outside_catalogue_raw_train_matches=int((~df.in_catalogue&df.raw_train_key_present).sum()),
            outside_catalogue_raw_coconut_direct_matches=int((~df.in_catalogue&(df.raw_coconut_direct_matches>0)).sum()),
            truth_mass_outside20=int((df.truth_min_ppm>20).sum()))
    result=dict(status='CATALOGUE_COVERAGE_DIAGNOSTIC_COMPLETE',utc=utc(),seconds=time.monotonic()-start,all=summarize(frame),
        historical_splits={str(k):summarize(g) for k,g in frame.groupby('historical_split')},
        cross_table=frame.groupby(['bottleneck','catalogue_source']).size().rename('queries').reset_index().to_dict('records'),
        limits=['All R10 labels already observed; no new confirmation','R10 Orbitrap and unknown collision energies, not timsTOF test',
                'Catalogue absence is only admitted train+COCONUT, not all PubChem or unseen chemistry','Expanded context is shortlist union, not exhaustive search',
                'Coverage and oracle headroom are not model accuracy','R10 optional ICE/GL candidate support recorded as degraded'],
        sealed_reserves_opened=False,training_performed=False,new_submission=False)
    save(HERE/'RESULTS.json',result)
    save(HERE/'state.json',dict(experiment='R53',stage='COMPUTED_PENDING_AUDIT',active_process=False,pid=os.getpid(),updated_utc=utc(),seconds=time.monotonic()-start))
    print(json.dumps(result['all'],indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        save(HERE/'state.json',dict(experiment='R53',stage='FAILED',active_process=False,updated_utc=utc(),error=traceback.format_exc()))
        raise
