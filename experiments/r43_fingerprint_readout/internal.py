import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
def evaluate_rows(scores,rows,targets,columns):
    values=np.zeros((len(columns),len(rows),4))
    for j,q in enumerate(rows):
        lo,hi=scores['offsets'][q:q+2];hit=np.flatnonzero(scores['keys'][lo:hi]==targets[q]);idx=int(hit[0]) if len(hit) else -1
        for k,c in enumerate(columns):values[k,j]=metric(scores['scores'][lo:hi,c],idx)
    return values
def main():
    assert not (HERE/'INTERNAL_RESULTS.json').exists();assert not (HERE/'INPUT_FREEZE.json').exists()
    start=time.monotonic();assert shutil.disk_usage(ROOT).free/1024**3>=20;state('SCORING_INTERNAL',active_process=True,pid=os.getpid())
    paths=[Path(__file__),HERE/'common.py',HERE/'PROTOCOL.txt',R36/'features/internal.npz',R35/'catalogue/fingerprints.npy',R35/'ranking/identity_keys.json',
      R34/'evaluation/internal/epoch08_pretrained_logits.npy',R34/'inputs/internal_ids.npy',R32/'data/training_identities.parquet',R36/'inputs/internal_roster.parquet',R36/'selection/selection.json',R36/'evaluation/internal_B/results.json']
    save(HERE/'INPUT_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in paths},recipes=RECIPES,query_labels_for_selection_only=True,sealed_read=False))
    f=loadz(R36/'features/internal.npz');packed=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r');logits=np.load(R34/'evaluation/internal/epoch08_pretrained_logits.npy',mmap_mode='r')
    arrays=[];keyarrays=[];offsets=[0];max_replay_error=0.
    for q in range(len(logits)):
        lo,hi=f['offsets'][q:q+2];bits=np.unpackbits(packed[f['rep_ids'][lo:hi]],axis=1).astype(float)
        keys,values=all_readouts(bits,logits[q],f['keys'][lo:hi],f['scale'][q],f['penalties'][lo:hi,3])
        bk,reference=groupmax(np.c_[f['fp'][lo:hi]-16*f['scale'][q]*f['penalties'][lo:hi,3],f['fp'][lo:hi]],f['keys'][lo:hi])
        np.testing.assert_array_equal(keys,bk);error=float(abs(values[:,[0,3]]-reference).max()) if len(keys) else 0.
        max_replay_error=max(max_replay_error,error);assert error<1e-8
        arrays.append(values);keyarrays.append(keys);offsets.append(offsets[-1]+len(keys))
        if (q+1)%1024==0:log('INTERNAL_SCORES',queries=q+1,seconds=time.monotonic()-start)
    scores=dict(scores=np.concatenate(arrays),keys=np.concatenate(keyarrays),offsets=np.array(offsets));np.savez_compressed(HERE/'internal_scores.npz',**scores)
    save(HERE/'SCORE_FREEZE.json',dict(utc=utc(),scores_sha256=sha(HERE/'internal_scores.npz'),query_answers_read=False,baseline_max_score_error=max_replay_error))
    # Only after all candidate scores are immutable, join already observed internal labels.
    roster=pd.read_parquet(R36/'inputs/internal_roster.parquet');ids=np.load(R34/'inputs/internal_ids.npy');meta=pd.read_parquet(R32/'data/training_identities.parquet').iloc[ids].reset_index(drop=True)
    assert np.array_equal(roster.key,meta.key);lookup={k:i for i,k in enumerate(read(R35/'ranking/identity_keys.json'))};targets=np.array([lookup[k] for k in meta.key])
    rowsA=np.flatnonzero(roster.selection_part.to_numpy()==0);rowsB=np.flatnonzero(roster.selection_part.to_numpy()==1);rare=meta.rare.to_numpy(bool)
    assert len(rowsA)==2095 and len(rowsB)==2001
    a=evaluate_rows(scores,rowsA,targets,list(range(len(RECIPES))));base=a[0];best=0;reports={}
    for j,recipe in enumerate(RECIPES):
        guard=guards(a[j],base,rare[rowsA]);eligible=guard['top1'] and guard['recall25'] and guard['rare'] and a[j,:,0].mean()>=base[:,0].mean()+.005
        reports[recipe]=dict(metrics=summarize(a[j]),guards=guard,eligible=bool(eligible))
        if eligible and a[j,:,0].mean()>a[best,:,0].mean()+1e-10:best=j
    selection=dict(status='FROZEN_BEFORE_B',utc=utc(),selected=RECIPES[best],column=best,reference=RECIPES[0],reports_A=reports,
        score_freeze_sha256=sha(HERE/'SCORE_FREEZE.json'),B_used_for_selection=False)
    save(HERE/'selection.json',selection);np.savez_compressed(HERE/'calibration_metrics.npz',metrics=a,rows=rowsA)
    # Measure only the chosen recipe and reference on B, not another search.
    b=evaluate_rows(scores,rowsB,targets,[0,best]);groups=meta.scaffold_group.to_numpy()[rowsB]
    delta=compare(b[1],b[0],groups);g=guards(b[1],b[0],rare[rowsB]);passed=best>0 and delta['mrr25']['delta']>=.005 and delta['mrr25']['ci95'][0]>0 and g['top1'] and g['recall25'] and g['rare']
    np.savez_compressed(HERE/'gate_B_metrics.npz',metrics=b,rows=rowsB)
    result=dict(status='PASS_INTERNAL_GATE' if passed else 'READOUT_INCREMENT_NOT_ESTABLISHED',utc=utc(),seconds=time.monotonic()-start,
       selection=selection,reference_B=summarize(b[0]),selected_B=summarize(b[1]),contrast_B=delta,guards_B=g,
       already_observed_internal=True,external_labels_read=False,development_labels_read=False,sealed_read=False,
       next_action='FROZEN_DEVELOPMENT_AND_EXTERNAL_TEST' if passed else 'CLOSE_NEGATIVE_AND_CHANGE_HYPOTHESIS')
    save(HERE/'INTERNAL_RESULTS.json',result);state(result['status'],active_process=False,pid=None);log('INTERNAL_COMPLETE',status=result['status'],selected=RECIPES[best],delta=delta['mrr25'],seconds=result['seconds'])
if __name__=='__main__':main()
