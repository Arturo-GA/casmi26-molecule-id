import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from core import np,pd,composition,huber,group_max,rank_metrics,make_permutation,query_scores
from prepare import atom_counts,internal_split
from threadpoolctl import threadpool_info

def main():
    start=time.monotonic();disk();state('TECHNICAL_PREFLIGHT',active_process=True,pid=os.getpid())
    assert read(R35/'COMPLETED_REVIEW.json')['status']=='COMPLETE_AUDITED_POSITIVE_DEVELOPMENT'
    checked=[]
    for panel in ('internal','development'):
        for model in ('pretrained','acquisition','scratch'):
            path=prediction_path(panel,model);m=read(prediction_manifest(panel,model));expected=m['files'][path.relative_to(R34).as_posix()]
            assert sha(path)==expected;values=np.load(path,mmap_mode='r');assert values.shape==(4096,105) and np.isfinite(values).all()
            checked.append(dict(panel=panel,model=model,sha256=expected))
    stats=read(R34/'inputs/target_statistics.json');contract=read(R32/'target_contract.json')
    assert contract['elements']==list(ELEMENTS)
    active=np.array(stats['property_active'][:12],bool)&(np.array(stats['property_positive_count'][:12])>=100)
    assert np.flatnonzero(~active).tolist()==[0,5,9]
    # Compare atom counting to existing targets on supervised-fit structures only.
    meta=pd.read_parquet(R32/'data/training_identities.parquet',columns=['smiles'])
    fit=np.load(R34/'inputs/fit_ids.npy');targets=np.load(R32/'data/properties_train.npy',mmap_mode='r')
    rng=np.random.default_rng(SEED);sample=rng.choice(fit,512,replace=False);timer=time.monotonic()
    for i in sample:assert np.array_equal(atom_counts(meta.smiles.iloc[i]),targets[i,:12])
    seconds=time.monotonic()-timer
    # Same composition -> identical penalty; element mismatch -> positive penalty.
    c1=atom_counts('CCO');c2=atom_counts('COC');assert np.array_equal(c1,c2)
    mu=np.array(stats['property_mean'][:12]);sd=np.array(stats['property_std'][:12]);pred=(np.log1p(c1.astype(float))-mu)/sd
    penalty=composition(pred,np.stack([c1,c2,atom_counts('CCCCN')]),stats)
    assert penalty[0]<1e-20 and penalty[1]<1e-20 and penalty[2]>0
    assert np.allclose(huber(np.array([-.5,0,.5,2.])),[.125,0,.125,1.5])
    ids,z=group_max(np.array([5,5,6]),np.array([10.,0.,2.])-np.array([100.,0.,1.]))
    assert ids.tolist()==[5,6] and z.tolist()==[0.,1.]
    result,_=rank_metrics(np.array([1,2,3]),np.array([2.,2.,1.]),2)
    assert np.allclose(result[:3],[.75,.5,1.])
    assert np.all(rank_metrics(np.array([1,2]),np.array([2.,1.]),3)[0]==0)
    # Lambda zero uses the exact frozen baseline, including its numerical tie order.
    fixture=dict(base_offsets=np.array([0,2]),base_ids=np.array([3,2]),base_scores=np.array([1.,1.-1e-12]))
    ii,ss=query_scores(fixture,0,'spectral_counts',0);assert np.array_equal(ii,fixture['base_ids']) and np.array_equal(ss,fixture['base_scores'])
    split=internal_split()
    with np.load(R35/'inputs/internal_observed.npz') as z:obs={k:z[k] for k in z.files}
    perm=make_permutation('internal',obs);changed=perm!=np.arange(len(perm))
    assert changed.sum()>0
    assert np.max(abs(np.median(obs['neutral'],axis=1)[perm]-np.median(obs['neutral'],axis=1)))<2.000001
    threads=threadpool_info();assert all(t['num_threads']==1 for t in threads)
    result=dict(status='PASS',utc=utc(),seconds=time.monotonic()-start,property_files=checked,
        reliable_targets=[n for n,a in zip(contract['property_names'][:12],active) if a],
        unsupported_targets=[n for n,a in zip(contract['property_names'][:12],active) if not a],
        fit_atom_targets_verified=512,benchmark_seconds=seconds,projected_catalogue_count_seconds=seconds/512*725059,
        split=split,internal_permuted_queries=int(changed.sum()),threadpools=threads,
        scientific_R36_predictions_evaluated=False,development_answers_read=False)
    save(HERE/'checks/preflight.json',result);state('PREFLIGHT_PASSED',active_process=False)
    log('R36_PREFLIGHT_PASS',projected_counts_minutes=result['projected_catalogue_count_seconds']/60,internal_split=split['partitions'],permuted_queries=int(changed.sum()))

if __name__=='__main__':main()
