import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r34_common import *
import numpy as np,pandas as pd,pyarrow as pa,traceback
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def boundaries(pairs,lengths):
    out=[0];size=blocks=0
    for i,p in enumerate(pairs):
        need=int(((lengths[p]+127)//128).sum())
        if size and (size==16 or blocks+need>128):out.append(i);size=blocks=0
        size+=1;blocks+=need
    out.append(len(pairs));return np.asarray(out,np.int64)

def main():
    assert not (HERE/'prepared.json').exists();start=time.monotonic();state('PREPARING',active_process=True,pid=os.getpid());disk()
    assert read(PROBE/'COMPLETE.json')['status']=='COMPLETE_AUDITED_NOT_ESTABLISHED'
    ids=pd.read_parquet(R32/'data/training_identities.parquet');ids['array_index']=np.arange(len(ids))
    pmeta=pd.read_parquet(PROBE/'inputs/metadata.parquet');internal=pmeta[pmeta.probe_split==1].array_index.to_numpy()
    fit=ids[(ids.role=='fit')&~ids.scaffold_group.isin(ids.iloc[internal].scaffold_group)].array_index.to_numpy()
    dev=pmeta[pmeta.probe_split==2].array_index.to_numpy();assert len(internal)==len(dev)==4096
    for a,b in [(fit,internal),(fit,dev),(internal,dev)]:
        for field in ['key','identity_group','scaffold_group']:assert not set(ids.iloc[a][field])&set(ids.iloc[b][field]),field
    output=HERE/'inputs';output.mkdir(exist_ok=True)
    for name,value in [('fit_ids',fit),('internal_ids',internal),('development_ids',dev)]:np.save(output/f'{name}.npy',value)
    role=np.full(len(ids),-1,np.int8);role[fit]=0;role[internal]=1;role[dev]=2;np.save(output/'identity_role.npy',role)
    mol=np.load(R32/'data/molecule.npy',mmap_mode='r');lengths=np.diff(np.load(R32/'data/offsets.npy',mmap_mode='r'))
    original=np.load(R33/'inputs/train_pairs.npy',mmap_mode='r');train=np.lib.format.open_memmap(output/'train_pairs.npy',mode='w+',dtype=np.int64,shape=(8,len(fit),2))
    counts=[]
    for epoch in range(8):
        selected=original[epoch][role[mol[original[epoch,:,0]]]==0];assert len(selected)==len(fit)
        assert np.array_equal(np.sort(mol[selected[:,0]]),fit) and np.array_equal(mol[selected[:,0]],mol[selected[:,1]])
        train[epoch]=selected;b=boundaries(selected,lengths);np.save(output/f'train_boundaries_{epoch}.npy',b);counts.append(len(b)-1)
    train.flush();ppairs=np.load(PROBE/'inputs/pairs.npy');psplit=np.load(PROBE/'inputs/split.npy')
    for name,split in [('internal',1),('development',2)]:
        pairs=ppairs[psplit==split];np.save(output/f'{name}_pairs.npy',pairs);np.save(output/f'{name}_boundaries.npy',boundaries(pairs,lengths))
    # Only supervised-fit structures may enter a negative target.
    fp=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r');properties=np.load(R32/'data/properties_train.npy',mmap_mode='r')
    y=np.unpackbits(fp[fit],axis=1);positive=y.sum(0);freq=(positive+.5)/(len(fit)+1);trans=np.log1p(properties[fit])
    stats=dict(fp_frequency=freq.tolist(),fp_positive_count=positive.tolist(),fp_active=((positive>0)&(positive<len(fit))).tolist(),
        fp_reporting=((positive>=20)&(positive<=len(fit)-20)).tolist(),positive_weight=np.clip(np.sqrt((1-freq)/freq),1,15).tolist(),
        property_mean=trans.mean(0).tolist(),property_std=np.maximum(trans.std(0),.05).tolist(),property_active=(trans.var(0)>1e-8).tolist(),
        property_positive_count=(properties[fit]>0).sum(0).tolist())
    save(output/'target_statistics.json',stats);del y
    formula_groups={str(k):v.index.to_numpy() for k,v in ids.iloc[fit].groupby('formula')};pop=np.array([i.bit_count() for i in range(256)],np.uint8)
    ones=pop[fp].sum(1);allowed={};hard={};identical_pairs=0;close_queries=0
    for row in fit:
        pool=formula_groups[str(ids.iloc[row].formula)];pool=pool[pool!=row]
        if len(pool):
            identical=np.all(fp[pool]==fp[row],axis=1);identical_pairs+=int(identical.sum());pool=pool[~identical]
        allowed[int(row)]=pool
        candidate=pool[ids.iloc[pool].scaffold_group.to_numpy()==ids.iloc[row].scaffold_group]
        if len(candidate):
            inter=pop[fp[candidate]&fp[row]].sum(1);similarity=inter/np.maximum(ones[candidate]+ones[row]-inter,1)
            close_queries+=int((similarity>=.65).any());order=np.lexsort((candidate,-similarity));hard[int(row)]=candidate[order[:4]]
        else:hard[int(row)]=np.array([],np.int64)
    negative=np.lib.format.open_memmap(output/'train_negatives.npy',mode='w+',dtype=np.int32,shape=(8,len(fit),8));negative[:]=-1
    for epoch in range(8):
        rng=np.random.default_rng(34034+epoch)
        for j,row in enumerate(mol[train[epoch,:,0]]):
            fixed=hard[int(row)];rest=allowed[int(row)];rest=rest[~np.isin(rest,fixed)]
            chosen=np.r_[fixed,rng.choice(rest,min(8-len(fixed),len(rest)),replace=False)]
            negative[epoch,j,:len(chosen)]=chosen
        print('PREPARED_EPOCH',epoch+1,flush=True)
    negative.flush()
    catalog_internal=ids.iloc[np.r_[fit,internal]].sort_index();ig={str(k):v.index.to_numpy().tolist() for k,v in catalog_internal.groupby('formula')}
    dg={str(k):v.index.to_numpy().tolist() for k,v in ids.groupby('formula')}
    save(output/'internal_pools.json',[ig[str(ids.iloc[i].formula)] for i in internal]);save(output/'development_pools.json',[dg[str(ids.iloc[i].formula)] for i in dev])
    ids[['array_index','key','formula','identity_group','scaffold_group','role','rare','elements']].to_parquet(output/'metadata.parquet',index=False)
    cfg=dict(model=read(R33/'config.json')['model'],seed=34034,arms=['pretrained','scratch','acquisition'],identity_epochs=8,
        optimizer=dict(lr=.0002,weight_decay=.01,foreach=False),warmup_fraction=.05,min_lr=.00002,gradient_clip=1.,
        ranking_weight=.1,ranking_temperature=10.,ranking_negatives=8,head_initialization='shared_R34_zero_final_layer_plus_fit_prior',
        max_identities_per_batch=16,max_blocks=128,cpu_threads=1,gpu_cap_gib=6,dtype='float32',tf32=False,
        checkpoint_every_steps=1000,initial_execution_cap_hours=16,selection='maximum_internal_conditional_MRR25_then_minimum_BCE',
        external_development_evaluation='once_after_training',confirmation_access=False)
    save(HERE/'config.json',cfg)
    sources={}
    for name in read(R33/'config.json')['training_data_allowlist']+['data/training_identities.parquet','foundation_model.py','training_io.py']:
        sources[(R32/name).relative_to(ROOT).as_posix()]=sha(R32/name)
    for p in [R33/'models/initial.pt',R33/'models/best_development.pt',PROBE/'inputs/metadata.parquet',PROBE/'inputs/pairs.npy']:
        sources[p.relative_to(ROOT).as_posix()]=sha(p)
    maxpair=int(np.argmax(lengths[train[0]].sum(1)));smoke_candidates=[j for j,row in enumerate(mol[train[0,:,0]]) if len(allowed[int(row)])>=3 and lengths[train[0,j]].sum()<1000]
    assert len(smoke_candidates)>=16
    technical=np.array(smoke_candidates[:8],np.int64);np.save(output/'technical_positions.npy',technical)
    result=dict(status='PREPARED_R34',utc=utc(),seconds=time.monotonic()-start,fit_identities=len(fit),internal_identities=len(internal),development_identities=len(dev),
        excluded_fit_identities=113228-len(fit),fit_scaffolds=int(ids.iloc[fit].scaffold_group.nunique()),
        supervised_fit_with_formula_rivals=sum(bool(len(v)) for v in allowed.values()),fit_with_close_same_scaffold_rival=close_queries,
        identical_fingerprint_directed_pairs_excluded=identical_pairs,rare_fit=int(ids.iloc[fit].rare.sum()),
        steps_by_epoch=counts,total_steps=sum(counts),view_presentations=int(8*len(fit)*2),worst_pair_position=maxpair,
        worst_pair_peaks=int(lengths[train[0,maxpair]].sum()),technical_positions=technical.tolist(),
        source_pins=sources,files={p.relative_to(HERE).as_posix():sha(p) for p in output.iterdir()},
        protocol_sha256=sha(HERE/'PROTOCOL.txt'),config_sha256=sha(HERE/'config.json'),prepare_sha256=sha(Path(__file__)),
        no_confirmation_access=True,free_disk_gib=disk())
    save(HERE/'prepared.json',result);state('PREPARED_PENDING_PREFLIGHT',active_process=False,pid=None)
    print(json.dumps({k:v for k,v in result.items() if k not in ['files','source_pins']},indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:state('PREPARATION_ERROR',active_process=False,pid=None,error=repr(exc),traceback=traceback.format_exc());raise
