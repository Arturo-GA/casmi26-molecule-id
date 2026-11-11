"""Independent rank/metric and raw-to-packed view alignment audit. No fitting."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
e=read(HERE/'evaluation.json');cases={c['case_id']:c for c in read(HERE/'phase_A_cases.json')};mapping=read(HERE/'work/case_mapping.json')
z=np.load(HERE/'work/frozen_scores.npz');a=np.load(HERE/'work/r10_features/arrays.npz');mols=read(HERE/'work/r10_features/molecules.json');cat=read(HERE/'reservoir/catalogue.json')
checks=0;alignment={};computed={k:[] for k in e['metrics']};rankings=read(HERE/'fixed_control_rankings.json')
for maprow,result in zip(mapping,e['cases']):
    bid=maprow['case_id'];assert bid==result['case_id'];c=cases[bid];qi=maprow['query_index'];lo,hi=z['offsets'][qi:qi+2]
    id_by_pool={m['pool_index']:m['candidate_id'] for m in maprow['candidates']};keys={m['candidate_id']:cat[m['smiles']]['key'] for m in maprow['candidates']}
    for si,seed in enumerate((8601,8602,8603)):
        expected=[id_by_pool[int(j)] for j in np.argsort(-z['scores'][si,lo:hi],kind='stable')][:25]
        assert expected==rankings[bid][f'R13_{seed}'];checks+=len(expected)
    for name,rr in rankings[bid].items():
        matches=np.array([keys[cid]==result['true_key'] for cid in rr]);hit=np.flatnonzero(matches)
        rank=int(hit[0])+1 if len(hit) else None;value=1/rank if rank else 0
        assert rank==result['methods'][name]['rank'] and value==result['methods'][name]['mrr25'];computed[name].append((int(rank==1),int(rank is not None and rank<=3),value));checks+=len(rr)
    alignment[bid]=[]
    for vi in np.flatnonzero(a['view_valid'][qi]):
        matches=[]
        for ri,r in enumerate(c['raw_views']):
            x=np.array(r['ms2_mzs']);y=np.array(r['ms2_normalized_intensities']);pr=r['precursor_mz'];ok=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<pr-1.5)&(y>0);x=x[ok];y=y[ok]
            if not len(x):continue
            ix=np.argsort(-y,kind='stable')[:128];ix=ix[np.argsort(x[ix])];xx=(x[ix]/1000).astype(np.float32);yy=np.sqrt(y[ix]/y[ix].max()).astype(np.float32)
            packed=a['spectra'][qi,vi];n=np.sum(packed[:,2]>0)
            if n==len(xx) and np.array_equal(xx,packed[:n,0]) and np.array_equal(yy,packed[:n,2]):matches.append(ri)
        assert len(matches)==1,(bid,int(vi),matches)
        r=c['raw_views'][matches[0]];alignment[bid].append(dict(view=f'V{vi+1}',raw_view_index=matches[0],instrument_type=r['instrument_type'],collision_energy_orig=r['collision_energy_orig'],adduct=r['adduct']));checks+=int(np.sum(a['spectra'][qi,vi,:,2]>0))
for name,values in computed.items():
    arr=np.array(values);m=e['metrics'][name];assert int(arr[:,0].sum())==m['correct_top1'];assert int(arr[:,1].sum())==m['correct_top3'];assert abs(arr[:,2].mean()-m['mrr25'])<1e-12
for phase in ('A','B'):assert sha(HERE/f'predictions_{phase}.json')==read(HERE/f'freeze_{phase}.json')['predictions_sha256']
assert sha(HERE/'sealed/answer_key.json')==read(HERE/'preparation_audit.json')['answer_key_sha256']
assert read(HERE/'freeze_A.json')['utc']<read(HERE/'freeze_B.json')['utc']<read(HERE/'unblind_event.json')['utc']
assert sum(not r['truth_in_pool'] for r in e['cases'])==len(e['truth_absent_from_pool'])
out=dict(status='PASS',ranking_and_peak_checks=checks,views_checked=sum(len(v) for v in alignment.values()),cases=30,predictions_unchanged=True,
         metric_totals_recomputed=True,model_rankings_recomputed_from_scores=True,raw_packed_alignment=alignment,
         evidence_limit='Audits consistency and chronology of saved files; not secure isolation of the assistant or independent chemical mechanism validation.')
(HERE/'audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k!='raw_packed_alignment'}))
