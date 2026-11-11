import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe_common import *
import numpy as np,pandas as pd,pyarrow as pa,traceback
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'prepared.json').exists();start=time.monotonic();state('PREPARING',active_process=True,pid=os.getpid());disk()
    done=read(R33/'TRAINING_COMPLETE.json');assert done['epochs']==8
    for name,expected in [('models/best_development.pt',done['best_checkpoint_sha256']),('models/last.pt',done['last_checkpoint_sha256'])]:assert sha(R33/name)==expected
    assert read(R33/'checks/completed_checkpoint_audit.json')['status']=='PASS_COMPLETED_CHECKPOINT_AUDIT'
    ids=pd.read_parquet(R32/'data/training_identities.parquet');mol=np.load(R32/'data/molecule.npy',mmap_mode='r')
    role=np.load(R32/'data/role.npy',mmap_mode='r');ids['array_index']=np.arange(len(ids))
    eligible=ids[ids.role=='fit'].copy();eligible['selection_group']=eligible.scaffold_group.map(lambda x:int(key_hash('inner:'+x)[:12],16)%10==0)
    eligible['pick']=eligible.key.map(lambda x:key_hash('identity:'+x))
    fit=eligible[~eligible.selection_group].sort_values('pick').head(32768).array_index.to_numpy()
    selection=eligible[eligible.selection_group].sort_values('pick').head(4096).array_index.to_numpy()
    dev=ids[ids.role=='development'].sort_values('key').array_index.to_numpy()
    assert (len(fit),len(selection),len(dev))==(32768,4096,4096)
    partitions=[fit,selection,dev]
    for a,b in [(fit,selection),(fit,dev),(selection,dev)]:
        for field in ['key','identity_group','scaffold_group']:assert not set(ids.iloc[a][field])&set(ids.iloc[b][field]),field
    all_ids=np.r_[fit,selection,dev];split=np.r_[np.zeros(len(fit),np.uint8),np.ones(len(selection),np.uint8),np.full(len(dev),2,np.uint8)]
    trainpairs=np.load(R33/'inputs/train_pairs.npy',mmap_mode='r')[0];devpairs=np.load(R33/'inputs/development_pairs.npy')
    lookup={int(mol[p[0]]):p for p in np.r_[trainpairs,devpairs]};pairs=np.array([lookup[int(i)] for i in all_ids])
    assert np.array_equal(mol[pairs[:,0]],all_ids) and np.array_equal(mol[pairs[:,1]],all_ids)
    assert (role[pairs[:len(fit)+len(selection)]]==0).all() and (role[pairs[-len(dev):]]==1).all()
    output=HERE/'inputs';output.mkdir(exist_ok=True)
    np.save(output/'identities.npy',all_ids);np.save(output/'split.npy',split);np.save(output/'pairs.npy',pairs)
    fp=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r');props=np.load(R32/'data/properties_train.npy',mmap_mode='r')
    np.save(output/'fingerprints.npy',fp[all_ids]);np.save(output/'properties.npy',props[all_ids])
    y=np.unpackbits(fp[fit],axis=1);freq=(y.sum(0)+.5)/(len(fit)+1);positive=y.sum(0)
    transformed=np.log1p(props[fit]);statistics=dict(fp_frequency=freq.tolist(),fp_positive_count=positive.tolist(),
        fp_active=((positive>0)&(positive<len(fit))).tolist(),fp_reporting=((positive>=20)&(positive<=len(fit)-20)).tolist(),
        positive_weight=np.clip(np.sqrt((1-freq)/freq),1,15).tolist(),
        property_mean=transformed.mean(0).tolist(),property_std=np.maximum(transformed.std(0),.05).tolist(),
        property_active=(transformed.var(0)>1e-8).tolist(),property_positive_count=(props[fit]>0).sum(0).tolist())
    save(output/'target_statistics.json',statistics)
    metadata=ids.iloc[all_ids].copy();metadata['probe_split']=split;metadata.to_parquet(output/'metadata.parquet',index=False)
    catalog=ids[['key','formula','scaffold_group']].copy();catalog.to_parquet(output/'catalog.parquet',index=False)
    formula_groups={str(k):v.index.to_numpy().tolist() for k,v in ids.groupby('formula')}
    pools=[formula_groups[str(ids.iloc[i].formula)] for i in dev];save(output/'formula_pools.json',pools)
    # Permutation uses only metadata and is fixed before extracting features.
    conditions=np.load(R32/'data/conditions.npy',mmap_mode='r');adduct=np.load(R32/'data/adduct.npy',mmap_mode='r');inst=np.load(R32/'data/instrument.npy',mmap_mode='r')
    bins={}
    for j,pair in enumerate(pairs[-len(dev):]):
        signature=tuple(sorted((int(adduct[r]),int(inst[r]),int(conditions[r,3]),int(round(conditions[r,1]*100/5)),
                                int(round(conditions[r,2]*100/5)),int(round(conditions[r,4]*3))) for r in pair))
        bins.setdefault((str(ids.iloc[dev[j]].formula),signature),[]).append(j)
    permutation=np.arange(len(dev));swappable=np.zeros(len(dev),bool)
    for group in bins.values():
        if len(group)>1:
            ordered=sorted(group,key=lambda j:key_hash('swap:'+str(ids.iloc[dev[j]].key)))
            permutation[ordered]=np.roll(ordered,1);swappable[ordered]=True
    np.save(output/'development_permutation.npy',permutation);np.save(output/'development_swappable.npy',swappable)
    cfg=dict(arms=['pretrained','random','acquisition','raw_acquisition'],feature_size=320,fit_identities=32768,selection_identities=4096,
        development_identities=4096,epochs=30,batch_size=256,learning_rate=.002,weight_decay=.01,seed=33334,clip=1.,
        evaluate_every_epochs=5,feature_std_floor=.001,source_checkpoint='R33/models/best_development.pt',
        fit_backbones=False,use_formula_as_input=False,cpu_threads=1,gpu_cap_gib=6,local_cap_hours=2)
    save(HERE/'config.json',cfg)
    n_pools=np.array(list(map(len,pools)))
    result=dict(status='PREPARED',utc=utc(),seconds=time.monotonic()-start,
        identities_by_partition=[len(fit),len(selection),len(dev)],scaffolds_by_partition=[int(ids.iloc[x].scaffold_group.nunique()) for x in partitions],
        rare_by_partition=[int(ids.iloc[x].rare.sum()) for x in partitions],catalog_structures=len(ids),
        multiple_candidate_queries=int((n_pools>=2).sum()),pool_size_quantiles=np.quantile(n_pools,[0,.5,.9,1]).tolist(),
        swappable_development_identities=int(swappable.sum()),no_confirmation_access=True,
        R32_training_ids_sha256=sha(R32/'data/training_identities.parquet'),
        checkpoint_pins={name:sha(R33/name) for name in ['models/best_development.pt','models/initial.pt']},
        code_pins={name:sha(R32/name) for name in ['foundation_model.py','training_io.py']},control_code_sha256=sha(R33/'control.py'),
        files={p.relative_to(HERE).as_posix():sha(p) for p in output.iterdir()},
        protocol_sha256=sha(HERE/'PROTOCOL.txt'),config_sha256=sha(HERE/'config.json'),prepare_sha256=sha(Path(__file__)),free_disk_gib=disk())
    save(HERE/'prepared.json',result);state('PREPARED_PENDING_EXTRACTION',active_process=False,pid=None)
    print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))

if __name__=='__main__':
    try:main()
    except BaseException as exc:state('PREPARE_ERROR',active_process=False,pid=None,error=repr(exc),traceback=traceback.format_exc());raise
