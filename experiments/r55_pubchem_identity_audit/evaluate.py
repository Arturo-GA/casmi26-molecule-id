"""Known-answer catalogue audit. No predictive accuracy is measured here."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import sys,json,gzip,time,collections
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/r49_tims_public_reliability'))
from r49_common import read,save,sha,utc,loadz,disk
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key,plain_key
import numpy as np,pandas as pd,pyarrow as pa
from rdkit import Chem,rdBase,RDLogger
from rdkit.Chem import rdMolDescriptors
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')

def supported(m):
    if m is None:return False
    zs={a.GetAtomicNum() for a in m.GetAtoms()}
    return bool(len(Chem.GetMolFrags(m))==1 and Chem.GetFormalCharge(m)==0 and
        not any(a.GetNumRadicalElectrons() for a in m.GetAtoms()) and 3<=m.GetNumHeavyAtoms()<=100 and
        6 in zs and zs<={1,5,6,7,8,9,14,15,16,17,34,35,53})

def main():
    t=time.monotonic();assert not (HERE/'RESULTS.json').exists()
    disk();out=HERE/'output';remote=read(out/'LOOKUP_COMPLETE.json')
    assert remote['status']=='ANSWER_AWARE_LOOKUP_COMPLETE_NOT_PREDICTIONS'
    for p,v in remote['files'].items():assert sha(out/p)==v['sha256'],p
    assert read(out/'DIAGNOSTIC_INPUT.json')==read(HERE/'DIAGNOSTIC_INPUT.json')
    assert read(out/'SOURCE_FREEZE.json')['files']==read(HERE/'EXPECTED_SOURCE_HASHES.json')
    for p,h in read(HERE/'PREPARED.json')['files'].items():assert sha(ROOT/p)==h,p
    r10=ROOT/'experiments/r10_r8_confirmation_0479_gpu';r37=ROOT/'experiments/r37_strong_base_transfer'
    paths=[HERE/'evaluate.py',HERE/'audit.py',ROOT/'tools/metric_key.py',out/'LOOKUP_COMPLETE.json',
        r10/'upload/labels.json',r37/'inputs/spectra.npz',ROOT/'experiments/r53_catalogue_coverage/per_query.parquet']
    save(HERE/'LOCAL_EVALUATION_FREEZE.json',dict(utc=utc(),rdkit=rdBase.rdkitVersion,numpy=np.__version__,
        files={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in paths},answer_aware_diagnostic=True))
    checks=[]
    for x in read(out/'alignment_controls.json'):
        plain=plain_key(x['smiles']);metric=metric_key(x['smiles'])
        checks.append(dict(source_row=x['source_row'],index_key=x['index_key'],plain_key=plain,metric_key=metric,
            index_agrees=bool(x['index_key'] in {plain,metric})))
    with gzip.open(out/'ORACLE_MATCHES_NOT_PREDICTIONS.jsonl.gz','rt',encoding='utf8') as f:raw=[json.loads(line) for line in f]
    assert len(raw)==remote['matching_source_rows'];assert len({x['source_row'] for x in raw})==len(raw)
    canon=[]
    for x in raw:
        m=Chem.MolFromSmiles(x['smiles']);key=metric_key(x['smiles'])
        canon.append(dict(**x,metric_key=key,computed_mass=float(rdMolDescriptors.CalcExactMolWt(m)) if m is not None else None,
            supported=supported(m),oracle_only=True))
    frame=pd.DataFrame(canon);assert len(frame)>0
    diag=HERE/'oracle_diagnostic';diag.mkdir(exist_ok=True)
    frame.to_parquet(diag/'canonical_matches_NOT_CANDIDATES.parquet',index=False)
    save(diag/'CANONICAL_FREEZE.json',dict(utc=utc(),rows=len(frame),sha256=sha(diag/'canonical_matches_NOT_CANDIDATES.parquet'),
        purpose='Catalogue diagnostic only; never use as a prediction candidate pool'))
    labels={x['molecule_id']:x for x in read(r10/'upload/labels.json')}
    roster=pd.read_parquet(ROOT/'experiments/r53_catalogue_coverage/per_query.parquet')
    obs=loadz(r37/'inputs/spectra.npz');grouped={k:g for k,g in frame.groupby('metric_key')};rows=[]
    for q,row in enumerate(roster.to_dict('records')):
        label=labels[row['molecule_id']];assert row['key']==label['key'];g=grouped.get(label['key'])
        ix=np.flatnonzero(obs['query']==q);pre=obs['precursor'][ix];neutral=obs['neutral'][ix]
        record={k:row[k] for k in ('molecule_id','key','historical_split','baseline_rank','expanded_pool_rank','bottleneck')}
        record.update(verified_catalogue=False,source_window=False,physical_window=False,supported_window=False,matching_rows=0,
            min_source_ppm=None,min_physical_ppm=None,known_annotation_inconsistent=bool(row['truth_min_ppm']>20))
        if g is not None:
            source_err=np.min(abs(g.mass.to_numpy(dtype=float)[:,None]-neutral[None,:])/pre[None,:]*1e6,axis=1)
            actual_err=np.min(abs(g.computed_mass.to_numpy(dtype=float)[:,None]-neutral[None,:])/pre[None,:]*1e6,axis=1)
            physical=(source_err<=20)&(actual_err<=20)
            record.update(verified_catalogue=True,source_window=bool(np.any(source_err<=20)),physical_window=bool(np.any(physical)),
                supported_window=bool(np.any(physical&g.supported.to_numpy(dtype=bool))),matching_rows=len(g),
                min_source_ppm=float(source_err.min()),min_physical_ppm=float(actual_err.min()))
        rows.append(record)
    queries=pd.DataFrame(rows);queries.to_parquet(HERE/'per_query.parquet',index=False)
    def summary(df):
        return dict(queries=len(df),verified_catalogue=int(df.verified_catalogue.sum()),verified_source_window=int(df.source_window.sum()),
            verified_physical_window=int(df.physical_window.sum()),verified_supported_window=int(df.supported_window.sum()),
            unresolved_lookup_miss=int((~df.verified_catalogue).sum()),known_annotation_inconsistent=int(df.known_annotation_inconsistent.sum()))
    missing=queries[queries.expanded_pool_rank==0];addition=int(missing.supported_window.sum())
    align=sum(x['index_agrees'] for x in checks);gate=bool(addition>=10 and align>=29)
    result=dict(status='BROAD_RETRIEVAL_HAS_VERIFIED_CATALOGUE_HEADROOM' if gate else 'CATALOGUE_HEADROOM_NOT_ESTABLISHED',utc=utc(),seconds=time.monotonic()-t,
        all=summary(queries),missing_expanded_context=summary(missing),missing_public25=summary(queries[queries.baseline_rank==0]),
        historical_splits={str(k):summary(g) for k,g in queries.groupby('historical_split')},
        source_matches=len(frame),metric_keys_in_matches=int(frame.metric_key.nunique()),alignment_matches=align,alignment_total=len(checks),
        alignment_checks=checks,proceed_to_query_only_test=gate,answer_aware_oracle=True,model_accuracy_measured=False,
        sealed_reserves_opened=False,new_submission=False,limitations=['Lookup misses are unresolved, not proof of absent chemistry',
        'All 512 cases already observed, mainly Orbitrap without CE','Answer-selected export forbidden as candidate pool for any model test',
        'Coverage can justify independent retrieval, not a leaderboard submission'])
    save(HERE/'RESULTS.json',result);print(json.dumps({k:result[k] for k in ('status','all','missing_expanded_context','source_matches','alignment_matches')},indent=2),flush=True)

if __name__=='__main__':main()
