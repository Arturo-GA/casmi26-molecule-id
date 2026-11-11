import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r47_common import *
sys.path.insert(0,str(R46))
from panel import metric,summary,contrast,eligible,METRICS
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'RESULTS.json').exists();start=time.monotonic();state('EVALUATING_FROZEN_OUTER',active_process=True,pid=os.getpid())
    for name,h in read(HERE/'prediction_freeze.json')['files'].items():assert sha(HERE/'predictions'/name)==h
    save(HERE/'EVALUATION_FREEZE.json',dict(utc=utc(),prediction_freeze_sha256=sha(HERE/'prediction_freeze.json'),files={p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__),HERE/'PROTOCOL.txt',HERE/'r47_common.py',R46/'panel.py']}))
    view=loadz(HERE/'inputs/views.npz');weights=loadz(HERE/'predictions/weights.npz');names=['original_two']+list(weights)
    f=loadz(R36/'features/development.npz');fp=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r');logits=np.load(HERE/'predictions/spectral_logits.npy',mmap_mode='r')
    meta=pd.read_parquet(R32/'data/training_identities.parquet',columns=['key','scaffold_group','rare']).iloc[view['identity_indices']].reset_index(drop=True)
    lookup={key:i for i,key in enumerate(read(R35/'ranking/identity_keys.json'))};truth=[];scores=[];keys_out=[];offsets=[0]
    metrics=np.zeros((len(names),len(meta),4))
    for q in range(len(meta)):
        lo,hi=f['offsets'][q:q+2];vl,vh=view['offsets'][q:q+2]
        bits=np.unpackbits(fp[f['rep_ids'][lo:hi]],axis=1).astype(float);single=bits@np.asarray(logits[vl:vh],float).T
        w=np.column_stack([weights[name][q,:vh-vl] for name in names[1:]]).astype(float);w/=w.sum(0)
        raw=np.column_stack([f['fp'][lo:hi],single@w])-16*f['scale'][q]*f['penalties'][lo:hi,3,None]
        unique,inverse=np.unique(f['keys'][lo:hi],return_inverse=True);grouped=np.full((len(unique),len(names)),-np.inf);np.maximum.at(grouped,inverse,raw)
        hit=np.flatnonzero(unique==lookup[meta.iloc[q].key]);at=int(hit[0]) if len(hit) else -1
        for i in range(len(names)):metrics[i,q]=metric(grouped[:,i],at)
        scores.append(grouped);keys_out.append(unique);truth.append(at);offsets.append(offsets[-1]+len(unique))
    np.savez_compressed(HERE/'evaluation/scores.npz',scores=np.concatenate(scores),keys=np.concatenate(keys_out),offsets=np.array(offsets),truth=np.array(truth),names=np.array(names))
    np.savez_compressed(HERE/'evaluation/metrics.npz',metrics=metrics,names=np.array(names),groups=meta.scaffold_group.to_numpy(dtype=str))
    baseline=read(R36/'evaluation/development/results.json')['arms']['mass_distance']['metrics']
    for i,name in enumerate(METRICS):assert abs(metrics[0,:,i].mean()-baseline[name])<=1/len(meta)
    by={name:metrics[i] for i,name in enumerate(names)};uniform=by['uniform'];context=by['context'];groups=meta.scaffold_group.to_numpy();rare=meta.rare.to_numpy(bool);tims=view['tims']
    counts=np.diff(view['offsets']);extra=counts>view['original_count'];shuffle=np.mean([by[f'shuffle_{i}'] for i in range(5)],axis=0)
    reports={name:dict(all=summary(m),tims=summary(m[tims]),rare=summary(m[rare]),extra=summary(m[extra]),by_view_count={str(k):summary(m[counts==k]) for k in np.unique(counts)}) for name,m in by.items()}
    comparisons={name:contrast(by[name],uniform,groups) for name in ('context','per_view','metadata')}
    comparisons.update(context_vs_per_view=contrast(context,by['per_view'],groups),context_vs_metadata=contrast(context,by['metadata'],groups),context_vs_shuffled=contrast(context,shuffle,groups),extra_views_only=contrast(uniform,by['original_two'],groups))
    primary=comparisons['context']['mrr25'];correct_assignment=comparisons['context_vs_shuffled']['mrr25']
    guards=dict(top1_and_recall=eligible(context,uniform),all_seeds_nonnegative=all((by[f'context_{seed}'][:,0]-uniform[:,0]).mean()>=0 for seed in (420,421,422)),
        tims_nonnegative=bool((context[tims,0]-uniform[tims,0]).mean()>=0),rare=bool((context[rare,0]-uniform[rare,0]).mean()>=-.02) if rare.sum()>=20 else True,
        correct_assignment=bool(correct_assignment['ci95'][0]>0))
    passed=bool(primary['delta']>=.005 and primary['ci95'][0]>0 and all(guards.values()))
    test_hist={1:55,2:97,3:99,4:106,5:24,6:19}
    reweighted={name:{m:float(sum(test_hist[k]*by[name][counts==k,i].mean() for k in test_hist)/400) for i,m in enumerate(METRICS)} for name in ('uniform','context','per_view','metadata')}
    result=dict(utc=utc(),status='FROZEN_MULTIVIEW_PASSES_OUTER_DEVELOPMENT' if passed else 'FROZEN_MULTIVIEW_OUTER_GATE_NOT_MET',gate_passed=passed,
        winner_fixed='context',queries=len(meta),reports=reports,comparisons=comparisons,guards=guards,shuffle_mean=summary(shuffle),
        test_view_histogram_reweighted_descriptive=reweighted,seconds=time.monotonic()-start,old_pair_baseline_replayed=True,sealed_read=False,
        public_base_transfer_established=False,selection_changed=False,upstream_pretraining_selected_on_this_previously_observed_panel=True,
        next_action='MATCHED_PUBLIC_0480_INTEGRATION_WITH_FROZEN_MODELS' if passed else 'AUDIT_STRATA_AND_FAILURE_NO_OUTER_TUNING_OR_EXTRA_EPOCHS')
    save(HERE/'RESULTS.json',result);state('COMPLETE_PENDING_AUDIT',active_process=False,pid=None,scientific_status=result['status']);log('OUTER_COMPLETE',status=result['status'],primary=primary,guards=guards)

if __name__=='__main__':main()
