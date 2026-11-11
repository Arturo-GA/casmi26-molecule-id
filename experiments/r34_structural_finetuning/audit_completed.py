"""Recompute final metrics with independent ranking, sklearn AP and cluster weights.

No training, selection, new predictions, external data or sealed-confirmation access.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r34_common import *
import numpy as np,pandas as pd,pyarrow as pa,sklearn,traceback
from sklearn.metrics import average_precision_score
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def independent_rank(scores,true_index):
    correct=float(scores[true_index]);ahead=sum(float(v)>correct+1e-6 for v in scores)
    tied=sum(abs(float(v)-correct)<=1e-6 for v in scores);assert tied>0
    ranks=range(ahead+1,ahead+tied+1)
    return [sum(1/r for r in ranks if r<=25)/tied,int(ahead==0)/tied,
        sum(r<=3 for r in ranks)/tied,(2*ahead+tied+1)/2]

def cluster_interval(delta,groups):
    unique,assignment=np.unique(groups,return_inverse=True);n=len(unique)
    assert n>=2
    counts=np.bincount(assignment,minlength=n);totals=np.bincount(assignment,weights=delta,minlength=n)
    rng=np.random.default_rng(333350);resamples=[]
    for _ in range(5000):
        multiplicity=np.bincount(rng.integers(n,size=n),minlength=n)
        resamples.append(float(np.dot(multiplicity,totals)/np.dot(multiplicity,counts)))
    return np.quantile(resamples,[.025,.975]).tolist()

def main():
    start=time.monotonic();save(HERE/'checks/review_state.json',dict(stage='AUDITING_COMPLETED_R34',utc=utc(),pid=os.getpid()))
    freeze=read(HERE/'RUN_FREEZE.json');done=read(HERE/'TRAINING_COMPLETE.json');complete=read(HERE/'RUN_COMPLETE.json')
    r=read(HERE/'development_results.json');curve=read(HERE/'learning_curve.json');cfg=read(HERE/'config.json');prep=read(HERE/'prepared.json')
    for name,h in freeze['files'].items():assert sha(HERE/name)==h,name
    for name,h in freeze['source_pins'].items():assert sha(ROOT/name)==h,name
    assert complete['training_complete_sha256']==sha(HERE/'TRAINING_COMPLETE.json')
    assert complete['development_results_sha256']==sha(HERE/'development_results.json')
    assert done['last_checkpoint_sha256']==sha(HERE/'models/last.pt')
    assert done['epochs']==8 and done['steps']==prep['total_steps']==54062 and done['presentations']==prep['view_presentations']==1704496
    assert read(HERE/'checks/input_audit.json')['status']=='PASS_R34_INPUT_AUDIT'
    events=[json.loads(line) for line in (HERE/'logs/train_attempt1.jsonl').read_text().splitlines() if line.strip()]
    assert all(a['step']<b['step'] for a,b in zip(events,events[1:])) and events[-1]['step']==54062
    assert events[-1]['presentations']==1704496 and {v['epoch'] for v in events}==set(range(1,9))
    assert all(np.isfinite(v['loss'][a]['total']) for v in events for a in cfg['arms'])
    assert max(v['peak_allocated_gib'] for v in events)<6
    assert not (HERE/'training_error.log').read_text().strip()
    for arm in cfg['arms']:
        winner=min(curve['history'],key=lambda h:(-h['arms'][arm]['mrr25'],h['arms'][arm]['fp_bce'],h['epoch']))
        assert winner['epoch']==done['best'][arm]['epoch']==curve['best'][arm]['epoch']
    ids=np.load(HERE/'inputs/development_ids.npy');fit=np.load(HERE/'inputs/fit_ids.npy');internal=np.load(HERE/'inputs/internal_ids.npy')
    metadata=pd.read_parquet(R32/'data/training_identities.parquet');dev=metadata.iloc[ids].reset_index(drop=True);groups=dev.scaffold_group.to_numpy()
    for a,b in [(fit,internal),(fit,ids),(internal,ids)]:
        for column in ['key','identity_group','scaffold_group']:assert not set(metadata.iloc[a][column])&set(metadata.iloc[b][column])
    assert (metadata.iloc[fit].role=='fit').all() and (metadata.iloc[ids].role=='development').all()
    fp=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r');properties=np.load(R32/'data/properties_train.npy',mmap_mode='r')
    target=np.unpackbits(fp[ids],axis=1).astype(bool);props=properties[ids];stats=read(HERE/'inputs/target_statistics.json')
    freq=np.array(stats['fp_frequency']);prior=np.log(freq/(1-freq));pools=read(HERE/'inputs/development_pools.json')
    sizes=np.array(list(map(len,pools)));eligible=sizes>=2;assert eligible.sum()==r['conditional_queries']==3556
    report_fp=np.array(stats['fp_reporting'])&(target.sum(0)>0)&(target.sum(0)<len(ids))
    pc=np.array(stats['property_positive_count']);report_prop=(pc>=20)&(pc<=len(fit)-20)&((props>0).sum(0)>0)&((props>0).sum(0)<len(ids))
    assert report_fp.sum()==r['fingerprint_bits_reported'] and report_prop[20:].sum()==r['motifs_reported']
    pop=np.array([i.bit_count() for i in range(256)],np.uint8);cardinality=pop[fp].sum(1);close=np.zeros(len(ids),bool)
    for j,pool in enumerate(pools):
        assert int(ids[j]) in pool and (metadata.iloc[pool].formula==dev.iloc[j].formula).all()
        pool=np.array(pool);shared=pop[fp[pool]&fp[ids[j]]].sum(1);similarity=shared/np.maximum(cardinality[pool]+cardinality[ids[j]]-shared,1)
        close[j]=bool(((pool!=ids[j])&(metadata.iloc[pool].scaffold_group.to_numpy()==dev.iloc[j].scaffold_group)&(similarity>=.65)).any())
    assert close.sum()==r['close_queries']==56
    perm=np.load(PROBE/'inputs/development_permutation.npy');swappable=np.load(PROBE/'inputs/development_swappable.npy')
    assert np.array_equal(np.sort(perm),np.arange(len(ids))) and np.array_equal(perm!=np.arange(len(ids)),swappable)
    assert (dev.formula.to_numpy()==dev.formula.to_numpy()[perm]).all() and swappable.sum()==342
    pairs=np.load(HERE/'inputs/development_pairs.npy');mol=np.load(R32/'data/molecule.npy',mmap_mode='r')
    assert np.array_equal(mol[pairs[:,0]],ids) and np.array_equal(mol[pairs[:,1]],ids)
    cond=np.load(R32/'data/conditions.npy',mmap_mode='r');adduct=np.load(R32/'data/adduct.npy',mmap_mode='r');inst=np.load(R32/'data/instrument.npy',mmap_mode='r')
    def signature(pair):
        return sorted((int(adduct[i]),int(inst[i]),int(cond[i,3]),int(round(cond[i,1]*100/5)),int(round(cond[i,2]*100/5)),int(round(cond[i,4]*3))) for i in pair)
    signatures=[signature(pair) for pair in pairs];assert all(signatures[i]==signatures[perm[i]] for i in np.flatnonzero(swappable))
    evaluation=read(HERE/'evaluation/development/best_internal.json')
    for name,h in evaluation['files'].items():assert sha(HERE/name)==h,name
    records={};metric_checks={};property_summary=read(HERE/'evaluation/development/properties.json');chosen=eligible&swappable
    for arm in cfg['arms']+['frequency_prior']:
        saved=np.load(HERE/f'evaluation/development/{arm}_final_per_identity.npz')
        if arm=='frequency_prior':logits=np.broadcast_to(prior,target.shape);p=np.zeros((len(ids),105))
        else:
            logits=np.load(HERE/f'evaluation/development/best_internal_{arm}_logits.npy',mmap_mode='r')
            p=np.load(HERE/f'evaluation/development/best_internal_{arm}_properties.npy',mmap_mode='r')
        # sklearn's multilabel wrapper uses take() per column, costly with the
        # F-contiguous boolean-selected matrix. Invoke the identical binary
        # metric directly on each contiguous column; do not copy the full panel.
        ap=np.array([average_precision_score(target[:,j],np.asarray(logits[:,j])) for j in np.flatnonzero(report_fp)])
        np.testing.assert_allclose(ap.mean(),r['summaries'][arm]['fp_macro_ap'],rtol=1e-12,atol=1e-12)
        label_ap=np.array([average_precision_score(props[:,j]>0,np.asarray(p[:,j])) for j in np.flatnonzero(report_prop)])
        expected=np.array([v for j,v in enumerate(property_summary['arms'][arm]['presence_ap']) if report_prop[j]])
        np.testing.assert_allclose(label_ap,expected,rtol=1e-12,atol=1e-12)
        loss=np.logaddexp(0,-np.asarray(logits,float)*(2*target.astype(float)-1)).mean(1)
        np.testing.assert_allclose(loss,saved['bce'],rtol=1e-12,atol=1e-12)
        ranks=[];swapped=[]
        for q,pool in enumerate(pools):
            bits=np.unpackbits(fp[pool],axis=1).astype(bool);truth=pool.index(int(ids[q]))
            scores=np.where(bits,np.asarray(logits[q],float),0.).sum(1)
            other=np.where(bits,np.asarray(logits[perm[q]],float),0.).sum(1)
            ranks.append(independent_rank(scores,truth));swapped.append(independent_rank(other,truth))
        ranks=np.asarray(ranks);swapped=np.asarray(swapped)
        np.testing.assert_allclose(ranks,saved['rankings'],rtol=1e-12,atol=1e-12);np.testing.assert_allclose(swapped,saved['swapped'],rtol=1e-12,atol=1e-12)
        for name,mask in [('conditional',eligible),('close',eligible&close),('rare',eligible&dev.rare.to_numpy())]:
            observed=r['summaries'][arm][name];assert int(mask.sum())==observed['n']
            np.testing.assert_allclose(ranks[mask,:3].mean(0),[observed['mrr25'],observed['top1'],observed['top3']],atol=1e-12)
        ci=cluster_interval(ranks[chosen,0]-swapped[chosen,0],groups[chosen])
        np.testing.assert_allclose(ci,r['summaries'][arm]['permutation']['ci95'],atol=1e-12)
        records[arm]=ranks;metric_checks[arm]=dict(rankings=2*len(ids),fingerprint_ap=len(ap),property_ap=len(label_ap),proper_losses=len(loss),permutation_ci=ci)
        print('AUDITED_METRICS',arm,flush=True)
    intervals={}
    for a,b in [('pretrained','scratch'),('pretrained','acquisition'),('scratch','acquisition')]:
        d=(records[a]-records[b])[:,0];record=r['comparisons'][a+'_vs_'+b]
        np.testing.assert_allclose(d[eligible].mean(),record['mrr_delta'],atol=1e-12)
        for field,mask in [('ci95',eligible),('close_ci95',eligible&close)]:
            interval=cluster_interval(d[mask],groups[mask]);np.testing.assert_allclose(interval,record[field],atol=1e-12);intervals[a+'_vs_'+b+'_'+field]=interval
    for arm in ['pretrained','scratch']:
        c=r['comparisons'][arm+'_vs_acquisition'];assert r['spectral_signal_gate'][arm]==bool(c['ap_delta']>0 and c['ci95'][0]>0 and r['summaries'][arm]['permutation']['delta']>0)
    c=r['comparisons']['pretrained_vs_scratch'];assert r['pretraining_advantage_gate']==bool(c['ap_delta']>0 and c['ci95'][0]>0)
    result=dict(status='PASS_R34_COMPLETED_METRIC_AUDIT',utc=utc(),seconds=time.monotonic()-start,
        frozen_hashes=len(freeze['files'])+len(freeze['source_pins']),prediction_hashes=len(evaluation['files']),log_events=len(events),
        checkpoint_selection='internal_only_reproduced',partition_overlap=False,sklearn_version=sklearn.__version__,
        recomputed=metric_checks,bootstrap_comparisons=intervals,bootstrap_replicates_per_interval=5000,
        spectral_signal_gate=r['spectral_signal_gate'],pretraining_advantage_gate=r['pretraining_advantage_gate'],
        confirmation_access=False,evidence_level='observed_development_closed_true_formula',independent_external_review=False,free_disk_gib=disk())
    save(HERE/'checks/completed_metrics_audit.json',result);save(HERE/'checks/review_state.json',dict(stage='METRICS_AUDITED_PENDING_CHECKPOINT_REPLAY',utc=utc(),pid=None))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        save(HERE/'checks/review_state.json',dict(stage='METRIC_AUDIT_ERROR',utc=utc(),error=repr(exc),traceback=traceback.format_exc(),pid=None));raise
