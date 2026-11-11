"""Read-only scientific audit of R8/R9 output; one CPU thread, no training."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
R6=ROOT/'r6_multiview_transfer_gpu/upload'
SEEDS=(8601,8602,8603)
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b): np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
def rr(r): return np.where(r<=25,1./r,0.)
panel=read(R6/'panel.json')
ids=np.array([i for i,r in enumerate(panel) if r['split'] not in ('train','validation')])
rows=[panel[i] for i in ids]
source=np.array([r['source'] for r in rows]);enveda=source=='enveda-180'
with np.load(R6/'arrays.npz') as a:
    counts=np.diff(a['offsets'])[ids];truth=a['truth'][ids];hard=a['hard'][ids]
offsets=np.r_[0,np.cumsum(counts)]
assert (truth>=0).all() and (truth<counts).all()
bootstrap_cache={}

def recompute(scores):
    assert len(scores)==offsets[-1] and np.isfinite(scores).all()
    # Same conservative 1e-6 tie rule specified by the experiment.
    result=[]
    for i,t in enumerate(truth):
        s=scores[offsets[i]:offsets[i+1]]
        result.append(int(np.count_nonzero(s>=s[t]-1e-6)))
    return np.array(result,dtype=np.int64)

def contrast(diff,mask,equal_source):
    selected=[r for r,k in zip(rows,mask) if k]
    key=(tuple(np.flatnonzero(mask)),equal_source)
    if key not in bootstrap_cache:
        parent=np.arange(len(selected));seen={}
        def root(i):
            while parent[i]!=i: parent[i]=parent[parent[i]];i=parent[i]
            return i
        for i,row in enumerate(selected):
            for field in ('formula','scaffold'):
                token=(field,row[field])
                if token in seen: parent[root(i)]=root(seen[token])
                seen[token]=i
        groups=np.unique([root(i) for i in range(len(selected))],return_inverse=True)[1]
        n=int(groups.max())+1
        sources=sorted({r['source'] for r in selected}) if equal_source else ['all']
        masks=[np.array([s=='all' or r['source']==s for r in selected]) for s in sources]
        group_counts=np.stack([np.bincount(groups[m],minlength=n) for m in masks])
        rng=np.random.default_rng(20261029);weights=[]
        while sum(len(w) for w in weights)<2000:
            w=rng.poisson(1.,size=(2200,n));weights.append(w[(w@group_counts.T>0).all(1)])
        weights=np.concatenate(weights)[:2000]
        bootstrap_cache[key]=(groups,sources,masks,weights,weights@group_counts.T)
    groups,sources,masks,w,den=bootstrap_cache[key]
    means=np.stack([diff[:,m].mean(1) for m in masks])
    sums=np.stack([np.bincount(groups[m],weights=diff[:,m].mean(0),minlength=w.shape[1]) for m in masks])
    draws=((w@sums.T)/den).mean(1)
    return dict(delta_mrr25=float(means.mean()),ci95=np.quantile(draws,[.025,.975]),
        per_seed_delta=means.mean(0),per_source_delta={s:float(v.mean()) for s,v in zip(sources,means)},dependency_groups=w.shape[1])

def audit(which):
    directory=ROOT/('r8_physical_evidence_gpu' if which==8 else 'r9_acquisition_robustness_gpu')
    out=directory/'remote_output';metrics=read(out/'metrics.json')
    assert metrics['status']=='COMPLETE' and metrics['kernel_sha256']==sha(directory/'kernel.py')
    assert metrics['exploratory_reused_test'] and not metrics['independent_confirmation']
    assert not metrics['oracle_formula'] and not metrics['competition_submission']
    assert read(out/'preflight_cuda_0.json')['status']=='PASS'
    assert not list(out.glob('failure*.json'))
    assert read(out/'evaluation_ids.json')==rows
    assert metrics['r6_manifest_sha256' if which==8 else 'r6_input_manifest_sha256']==sha(R6/'input_manifest.json')
    if which==8: assert metrics['r8_manifest_sha256']==sha(directory/'upload/r8_manifest.json')
    arms=('coverage','differential','scrambled') if which==8 else ('clean','quality','quality_views')
    modes=('clean',) if which==8 else ('clean','stress')
    ranks={mode:{arm:[] for arm in ('frozen',)+arms} for mode in modes}
    arrays=0;verified=0;scalars=0;selection=[];baseline={}
    for seed in SEEDS:
        for arm in arms:
            h=read(out/f'history_{arm}_{seed}.json');s=read(out/f'selection_{arm}_{seed}.json')
            best=max(h,key=lambda r:r['validation_mrr25'])
            assert s in metrics['selection'] and best['epoch']==s['best_epoch']
            close(best['validation_mrr25'],s['validation_mrr25'])
            assert len(h)==s['epochs_run']+(which==9)
            assert s['finished_unix']<=read(out/'training_complete.json')['updated_unix']
            selection.append(s)
        for mode in modes:
            base_scores=None
            for arm in arms if which==8 else ('frozen',)+arms:
                name=f'evaluation_{arm}_{seed}'+('' if which==8 else '_'+mode)+'.npz'
                with np.load(out/name) as a:
                    np.testing.assert_array_equal(a['ids'],ids)
                    scores=a['scores'];actual=recompute(scores);np.testing.assert_array_equal(actual,a['ranks'])
                    ranks[mode][arm].append(actual);verified+=len(actual);scalars+=len(scores);arrays+=1
                    if which==8:
                        assert np.isfinite(a['residual']).all() and abs(a['residual']).max()<=4.00001
                        np.testing.assert_array_equal(scores,a['base_scores']+a['residual'])
                        np.testing.assert_array_equal(recompute(a['base_scores']),a['baseline_ranks'])
                        if base_scores is None:
                            base_scores=a['base_scores'].copy();ranks[mode]['frozen'].append(a['baseline_ranks'].copy())
                            baseline[seed]=base_scores
                        else: np.testing.assert_array_equal(base_scores,a['base_scores'])
                    elif mode=='clean' and arm=='frozen': baseline[seed]=scores.copy()
                    elif which==9 and arm!='frozen' and read(out/f'selection_{arm}_{seed}.json')['best_epoch']==0:
                        with np.load(out/f'evaluation_frozen_{seed}_{mode}.npz') as b:
                            np.testing.assert_array_equal(scores,b['scores'])
    ranks={mode:{a:np.stack(v) for a,v in d.items()} for mode,d in ranks.items()}
    masks=dict(enveda=enveda,ood=~enveda,hard=hard,enveda_hard=hard&enveda)
    masks.update({'source_'+s:source==s for s in set(source)})
    comparisons=0
    for name,p in metrics['panels'].items():
        mode,key=('clean',name) if which==8 else name.split('/')
        mask=masks[key];assert p['n']==int(mask.sum())
        values={arm:rr(r[:,mask]) for arm,r in ranks[mode].items()}
        for arm,v in values.items():
            measured=p['arms'][arm];r=ranks[mode][arm][:,mask]
            close(measured['mrr25'],v.mean());close(measured['per_seed'],v.mean(1))
            close(measured['top1'],(r==1).mean());close(measured['recall25'],(r<=25).mean())
        for comparison,c in p['comparisons'].items():
            left,right=comparison.split('_minus_');diff=values[left]-values[right]
            measured=contrast(diff,mask,which==9 and key=='ood')
            for k in ('delta_mrr25','ci95','per_seed_delta','dependency_groups'):close(c[k],measured[k])
            for s,d in c['per_source_delta'].items(): close(d,measured['per_source_delta'][s])
            if which==8:
                l=ranks[mode][left][:,mask];r=ranks[mode][right][:,mask]
                close(c['top1_fixed_per_seed'],((l==1)&(r!=1)).sum(1))
                close(c['top1_lost_per_seed'],((l!=1)&(r==1)).sum(1))
            comparisons+=1
    report=dict(status='PASS',experiment=which,verified_ranks=verified,verified_scores=scalars,
        verified_prediction_arrays=arrays,verified_contrasts_including_ci=comparisons,models=9,
        kernel_and_input_hashes=True,selection_validation_only=True,
        mean_mrr_not_ensemble=True,exploratory_reused_panel=True,primary=metrics['primary'],gate=metrics['gate'],
        selected_epochs={s['arm']+'_'+str(s['seed']):s['best_epoch'] for s in selection},
        total_epochs=sum(s['epochs_run'] for s in selection),elapsed_seconds=metrics['elapsed_seconds'])
    (directory/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (directory/'output_checksums.json').write_text(json.dumps({p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()},indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));return baseline

if __name__=='__main__':
    a=audit(8);b=audit(9)
    cross={}
    for seed in SEEDS:
        np.testing.assert_array_equal(recompute(a[seed]),recompute(b[seed]))
        cross[str(seed)]=dict(ranks_identical=True,scores_bit_identical=bool(np.array_equal(a[seed],b[seed])),
            max_abs_score_difference=float(abs(a[seed]-b[seed]).max()),
            mean_abs_score_difference=float(abs(a[seed]-b[seed]).mean()))
    report=dict(status='PASS_RANKS_IDENTICAL',seeds=cross,
        note='Different AMP inference batches/caches; scores are not bit-identical. All 5223 frozen ranks match. Within R8, all three arms use identical base scores.')
    (ROOT/'r8_r9_cross_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
