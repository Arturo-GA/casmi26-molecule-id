"""Read-only audit of downloaded R4/R5 results against the frozen candidate pools."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import argparse,hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
def rr(r):return np.where(r<=25,1./r,0.)
def rank(score,truth):return 1+int(np.sum(np.delete(score,truth)>=score[truth]-1e-6))

def main():
    p=argparse.ArgumentParser();p.add_argument('folder');args=p.parse_args()
    folder=Path(args.folder).resolve();out=folder/'remote_output'
    metrics=json.loads((out/'metrics.json').read_text());pre=json.loads((out/'preflight.json').read_text())
    assert metrics['status']=='COMPLETE' and pre['status']=='PASS'
    # Kaggle executes LF-normalized source; Windows build.py saved CRLF locally.
    source=(folder/'kernel.py').read_bytes()
    assert metrics['kernel_sha256'] in {hashlib.sha256(source).hexdigest(),hashlib.sha256(source.replace(b'\r\n',b'\n')).hexdigest()}
    inputs=ROOT/'experiments/r3_graph_residual_gpu/upload'
    assert metrics['input_manifest_sha256']==hashlib.sha256((inputs/'input_manifest.json').read_bytes()).hexdigest()
    manifest=json.loads((inputs/'input_manifest.json').read_text())
    for filename,expected in manifest['files'].items():
        assert hashlib.sha256((inputs/filename).read_bytes()).hexdigest()==expected,filename
    assert metrics['oracle_formula'] and metrics['shared_r3_benchmark'] and not metrics['independent_replication']
    panel=json.loads((ROOT/'experiments/r3_graph_residual_gpu/upload/panel.json').read_text())
    ids=np.array([i for i,row in enumerate(panel) if row['split']=='evaluation'])
    with np.load(ROOT/'experiments/r3_graph_residual_gpu/upload/r3_arrays.npz') as a:
        input_offsets=a['offsets'];input_physical=a['physical']
        counts=np.diff(input_offsets)[ids];truth=a['truth'][ids];hard=a['hard'][ids]
    physical=np.concatenate([input_physical[input_offsets[i]:input_offsets[i+1]] for i in ids])
    offsets=np.r_[0,np.cumsum(counts)]
    baseline=np.array([rank(physical[offsets[i]:offsets[i+1]],truth[i]) for i in range(len(ids))])
    ranks=np.load(out/'ranks.npz');scores=np.load(out/'scores.npz');neural=np.load(out/'neural_components.npz')
    assert len(metrics['selection'])==6 and len(ranks.files)==6
    detail={};values={};checked=0
    for selected in metrics['selection']:
        arm,seed=selected['arm'],selected['seed'];key=f'evaluation_{arm}_{seed}'
        assert (out/f'model_{arm}_{seed}.pt').exists()
        history=json.loads((out/f'history_{arm}_{seed}.json').read_text())
        maximum=max(row['validation_mrr25'] for row in history)
        assert selected['validation_mrr25']==maximum
        assert history[selected['best_epoch']-1]['validation_mrr25']==maximum
        assert np.isfinite(scores[key]).all() and len(scores[key])==int(counts.sum())
        assert np.isfinite(neural[key]).all() and len(neural[key])==int(counts.sum())
        actual=np.array([rank(scores[key][offsets[i]:offsets[i+1]],truth[i]) for i in range(len(ids))])
        np.testing.assert_array_equal(actual,ranks[key]);checked+=len(actual)
        values.setdefault(arm,[]).append(rr(actual))
        detail[arm+'_'+str(seed)]=dict(best_epoch=selected['best_epoch'],epochs=len(history),
            better_than_physical=int((actual<baseline).sum()),worse_than_physical=int((actual>baseline).sum()),
            top1_fixed=int(((actual==1)&(baseline!=1)).sum()),top1_lost=int(((actual!=1)&(baseline==1)).sum()))
    for subset,mask in [('all',np.ones(len(ids),bool)),('hard',hard)]:
        reported=metrics['panels']['evaluation/'+subset]
        assert reported['n']==int(mask.sum())
        for arm,rows in values.items():
            matrix=np.stack(rows)[:,mask]
            np.testing.assert_allclose(matrix.mean(),reported['arms'][arm]['mrr25'],rtol=0,atol=1e-12)
        for name,comp in reported['comparisons'].items():
            left,right=name.split('_minus_')
            l=np.stack(values[left])[:,mask]
            r=rr(baseline[mask])[None,:] if right=='r1' else np.stack(values[right])[:,mask]
            np.testing.assert_allclose((l-r).mean(),comp['delta_mrr25'],atol=1e-12,rtol=0)
            np.testing.assert_allclose((l-r).mean(1),comp['per_seed_delta'],atol=1e-12,rtol=0)
    report=dict(status='PASS',experiment=metrics['experiment'],verified_ranks=checked,
        verified_models=6,verified_candidate_scores=sum(len(scores[k]) for k in scores.files),
        input_and_kernel_hashes_checked=True,checkpoint_selection='validation_only',diagnostics=detail,
        primary=metrics['primary'],gate=metrics['gate'],elapsed_seconds=metrics['elapsed_seconds'])
    (folder/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
