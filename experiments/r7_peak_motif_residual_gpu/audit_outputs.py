"""Post-run audit: recompute ranks and verify formula groups were preserved."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'remote_output';R6=HERE.parent/'r6_multiview_transfer_gpu/upload'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rr(r):return np.where(r<=25,1./r,0.)
def rank(s,t):return 1+int(np.sum(np.delete(s,t)>=s[t]-1e-6)) if t>=0 else 10**9
def main():
    metrics=read(OUT/'metrics.json');assert metrics['status']=='COMPLETE'
    assert metrics['kernel_sha256']==sha(HERE/'kernel.py')
    assert metrics['r7_manifest_sha256']==sha(HERE/'upload/r7_manifest.json')
    assert metrics['r6_manifest_sha256']==sha(R6/'input_manifest.json')
    assert metrics['exploratory_reused_test'] and not metrics['independent_confirmation'] and not metrics['oracle_formula']
    assert read(OUT/'preflight_cuda_0.json')['status']=='PASS'
    panel=read(R6/'panel.json');ids=np.array([i for i,r in enumerate(panel) if r['split'] not in ('train','validation')])
    assert read(OUT/'evaluation_ids.json')==[panel[i] for i in ids]
    with np.load(R6/'arrays.npz') as a:
        input_offsets=a['offsets'];truth=a['truth'][ids];cids=a['cand_ids'];hard=a['hard'][ids]
    with np.load(HERE/'upload/motifs.npz') as a:groups=a['formula_group']
    counts=np.diff(input_offsets)[ids];offsets=np.r_[0,counts.cumsum()]
    flat=np.concatenate([np.arange(input_offsets[i],input_offsets[i+1]) for i in ids]);fg=groups[cids[flat]]
    values={a:[] for a in ('frozen','global','peaks')};ranks={a:[] for a in values}
    checked=0;score_count=0;preserved=0
    for seed in (8601,8602,8603):
        base_ranks=None;base_scores=None
        for arm in ('global','peaks'):
            name=f'{arm}_{seed}';selection=read(OUT/f'selection_{name}.json');history=read(OUT/f'history_{name}.json')
            assert selection in metrics['selection']
            assert selection['epochs_run']==len(history)
            best=max(history,key=lambda r:r['validation_mrr25'])
            assert best['epoch']==selection['best_epoch'] and best['validation_mrr25']==selection['validation_mrr25']
            assert selection['finished_unix']<=read(OUT/'training_complete.json')['updated_unix']
            with np.load(OUT/f'evaluation_{name}.npz') as a:
                np.testing.assert_array_equal(a['ids'],ids)
                score=a['scores'];base=a['base_scores'];residual=a['residual'];actual=[];baseline=[]
                assert all(len(v)==offsets[-1] and np.isfinite(v).all() for v in (score,base,residual))
                assert np.abs(residual).max()<=3.00001
                for i,t in enumerate(truth):
                    lo,hi=offsets[i:i+2];g=fg[lo:hi];original=base[lo:hi];new=score[lo:hi]
                    raw=original+residual[lo:hi]
                    for group in np.unique(g):
                        ix=np.flatnonzero(g==group)
                        np.testing.assert_array_equal(np.sort(original[ix]),np.sort(new[ix]))
                        order=ix[np.argsort(-raw[ix],kind='stable')]
                        np.testing.assert_array_equal(new[order],np.sort(original[ix])[::-1])
                        preserved+=1
                    actual.append(rank(new,t));baseline.append(rank(original,t))
                np.testing.assert_array_equal(actual,a['ranks']);np.testing.assert_array_equal(baseline,a['baseline_ranks'])
                if base_ranks is None:base_ranks=np.array(baseline);base_scores=base.copy()
                else:
                    np.testing.assert_array_equal(base_ranks,baseline);np.testing.assert_array_equal(base_scores,base)
                ranks[arm].append(actual);values[arm].append(rr(np.array(actual)));checked+=len(actual);score_count+=len(score)
        ranks['frozen'].append(base_ranks);values['frozen'].append(rr(base_ranks))
    ranks={a:np.array(v) for a,v in ranks.items()};values={a:np.stack(v) for a,v in values.items()}
    rows=[panel[i] for i in ids];enveda=np.array([r['split']=='evaluation' for r in rows]);source=np.array([r['source'] for r in rows])
    masks=dict(enveda_new=enveda,ood_all=~enveda,hard=hard,enveda_hard=enveda&hard)
    for s in set(source):masks['source_'+s]=source==s
    for name,reported in metrics['panels'].items():
        mask=masks[name];assert int(mask.sum())==reported['n']
        for arm,measured in reported['arms'].items():
            np.testing.assert_allclose(measured['mrr25'],values[arm][:,mask].mean(),atol=1e-12,rtol=0)
            np.testing.assert_allclose(measured['per_seed'],values[arm][:,mask].mean(1),atol=1e-12,rtol=0)
            np.testing.assert_allclose(measured['top1'],(ranks[arm][:,mask]==1).mean(),atol=1e-12,rtol=0)
        for name,measured in reported['comparisons'].items():
            left,right=name.split('_minus_');difference=values[left][:,mask]-values[right][:,mask]
            np.testing.assert_allclose(measured['delta_mrr25'],difference.mean(),atol=1e-12,rtol=0)
            np.testing.assert_allclose(measured['per_seed_delta'],difference.mean(1),atol=1e-12,rtol=0)
    report=dict(status='PASS',verified_ranks=checked,verified_scores=score_count,preserved_formula_groups=preserved,
        models=6,kernel_and_input_hashes=True,paired_baselines_identical=True,selection_validation_only=True,
        scientific_scope='Exploratory reused R6 panel; independent confirmation required',primary=metrics['primary'],gate=metrics['gate'])
    (HERE/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
