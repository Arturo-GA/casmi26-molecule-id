"""Retrospective, allowed-data-only audit. Never reads a sealed reserve."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[n]='1'
import json, hashlib, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
R32=ROOT/'experiments/r32_representation_foundation'
R34=ROOT/'experiments/r34_structural_finetuning'
def utc():return datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def main():
    start=time.monotonic();assert not (HERE/'RESULTS.json').exists()
    save(HERE/'state.json',dict(status='RUNNING',pid=os.getpid(),started_utc=utc()))
    paths=[R32/'data/training_identities.parquet',R32/'data/packed_metadata.parquet',R32/'data/fingerprints_train.npy',
           R34/'inputs/identity_role.npy',R34/'inputs/fit_ids.npy',R34/'inputs/internal_ids.npy',R34/'inputs/development_ids.npy',
           R32/'census.py',R34/'prepare.py',ROOT/'experiments/r33_spectral_pretraining/config.json']
    # Optional historical path is resolved from the real directory, never glob sealed data.
    if not paths[-1].exists():paths.pop()
    pins={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    ids=pd.read_parquet(paths[0]);role=np.load(R34/'inputs/identity_role.npy')
    assert len(role)==len(ids) and set(np.unique(role))<={-1,0,1,2}
    sets={name:np.load(R34/f'inputs/{name}_ids.npy') for name in ('fit','internal','development')}
    for code,(name,rows) in enumerate(sets.items()):assert np.all(role[rows]==code)
    overlaps={}
    for a,b in [('fit','internal'),('fit','development'),('internal','development')]:
        overlaps[a+'__'+b]={col:len(set(ids.iloc[sets[a]][col])&set(ids.iloc[sets[b]][col]))
                            for col in ('key','identity_group','scaffold_group','smiles')}
    assert all(v==0 for pair in overlaps.values() for v in pair.values()),overlaps
    meta=pd.read_parquet(paths[1]);lookup=dict(zip(ids.molecule_index,role))
    meta['supervised_role']=meta.molecule_index.map(lookup)
    assert meta.supervised_role.notna().all()
    used=meta[meta.supervised_role>=0]
    sig=used.groupby('signature').agg(roles=('supervised_role','nunique'),identities=('molecule_index','nunique'),rows=('row_id','size'))
    cross=sig[sig.roles>1];assert len(cross)==0, 'Exact spectral signature crosses roles'
    fps=np.load(paths[2],mmap_mode='r')
    fp_hash=[hashlib.sha256(v.tobytes()).hexdigest() for v in fps]
    fp=pd.DataFrame(dict(hash=fp_hash,role=role,key=ids.key,formula=ids.formula,scaffold=ids.scaffold_group))
    fg=fp[fp.role>=0].groupby('hash').agg(roles=('role','nunique'),identities=('key','nunique'),scaffolds=('scaffold','nunique'),formulas=('formula','nunique'))
    tied=fg[fg.identities>1];crossfp=fg[fg.roles>1]
    # Static code evidence: exact source lines rather than a claim inferred from names.
    targets={
      'gold_dependent_quality_filter':(R32/'census.py',['precursor_error_ppm','abs(err)>20']),
      'fit_only_ranking_negatives':(R34/'prepare.py',['formula_groups=','identical=np.all','fp[fit]']),
      'closed_diagnostic_pool':(R34/'prepare.py',['development_pools.json','internal_pools.json']),
      'heldout_checkpoint_reuse':(R34/'prepare.py',['best_development.pt']),
      'fusion_lock':(ROOT/'experiments/r39_condition_dropout/checks/fusion_bound_pre_results.json',[])
    }
    evidence={}
    for name,(path,tokens) in targets.items():
        if path.exists():
            lines=path.read_text(encoding='utf-8-sig').splitlines()
            evidence[name]=dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path),
                lines=[dict(line=i+1,text=line) for i,line in enumerate(lines) if any(t in line for t in tokens)])
    result=dict(status='COMPLETE',utc=utc(),seconds=time.monotonic()-start,source_pins=pins,
      identity_counts={k:len(v) for k,v in sets.items()},excluded_allowed_identities=int((role<0).sum()),
      split_overlaps=overlaps,spectral_rows_checked=len(used),spectral_signature_groups=len(sig),
      cross_role_exact_spectral_signatures=len(cross),multi_identity_spectral_signatures=int((sig.identities>1).sum()),
      duplicate_fingerprint_groups=len(tied),cross_role_fingerprint_groups=len(crossfp),
      cross_role_fingerprint_identities=int(crossfp.identities.sum()),
      cross_role_fingerprint_formulas_differ=int((crossfp.formulas>1).sum()),
      fingerprint_tie_interpretation='Representational aliasing is not automatically identity leakage. Distinct canonical keys may map to the same hashed Morgan vector.',
      code_evidence=evidence,sealed_reserves_read=False,
      conclusion='No direct identity/group/SMILES/exact-spectrum leakage detected in supervised R34 splits. Selection and deployment biases remain.',
      limits=['R33 selected a pretext checkpoint on the later observed development set: not fresh confirmation.',
      'R32 filtered some spectra with precursor_error_ppm derived from the true structure; open-retrieval coverage is conditional on this selection.',
      'Closed pools include the true answer and use true formula: diagnostic only.',
      'Own training separation does not imply public-weight non-exposure.',
      'R10 is already observed, predominantly Orbitrap with missing CE, and the matched local base is 0.479 rather than the newly scored 0.480.',
      'R39 fixed alpha0.10 freezes first two supported slots; unchanged Top1 does not test a free reorderer. Solo transfer remains weak.',
      'Fingerprint equality cannot certify molecular identity or remove tautomer/salt aliases; declared identity groups and exact spectra were checked.'])
    save(HERE/'RESULTS.json',result)
    save(HERE/'state.json',dict(status='COMPLETE',active_process=False,pid=None,completed_utc=utc(),seconds=result['seconds']))
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_pins','code_evidence')},indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
