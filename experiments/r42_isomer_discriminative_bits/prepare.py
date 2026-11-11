import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r42_common import *
import numpy as np,pandas as pd,pyarrow as pa
from rdkit import Chem,RDLogger
from rdkit.Chem import rdMolDescriptors
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
def main():
    assert not (HERE/'prepared.json').exists();start=time.monotonic();disk();state('PREPARING',active_process=True,pid=os.getpid())
    for n in ('inputs','models','checks','evaluation','predictions','cache'):(HERE/n).mkdir(exist_ok=True)
    ids=pd.read_parquet(R32/'data/training_identities.parquet');fp=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r')
    fit=np.load(R34/'inputs/fit_ids.npy');role=np.load(R34/'inputs/identity_role.npy');pop=np.array([i.bit_count() for i in range(256)],np.uint8)
    ones=pop[fp].sum(1);groups={k:g.index.to_numpy() for k,g in ids.iloc[fit].groupby('formula')};nearest={};sim={}
    hashes={int(i):hashlib.sha256(('R42-fit|'+str(ids.iloc[i].key)).encode()).hexdigest() for i in fit}
    for j,i in enumerate(fit):
        pool=groups[ids.iloc[i].formula];pool=pool[(pool!=i)&~np.all(fp[pool]==fp[i],axis=1)]
        if len(pool):
            inter=pop[fp[pool]&fp[i]].sum(1);s=inter/np.maximum(ones[pool]+ones[i]-inter,1)
            where=int(np.lexsort((pool,-s))[0]);nearest[int(i)]=int(pool[where]);sim[int(i)]=float(s[where])
        if (j+1)%20000==0:log('FIT_NEIGHBORS',done=j+1,total=len(fit))
    hard=sorted(nearest,key=lambda i:(-sim[i],hashes[i]))[:8192]
    other=sorted(set(nearest)-set(hard),key=lambda i:hashes[i])[:8192]
    chosen=np.array(hard+other,np.int64);assert len(chosen)==16384
    np.save(HERE/'inputs/fit_ids.npy',chosen);save(HERE/'inputs/nearest_fit.json',{str(i):nearest[i] for i in chosen})
    meta=ids.iloc[chosen][['key','formula','scaffold_group','rare']].copy();meta['nearest_similarity']=[sim[int(i)] for i in chosen];meta['hard_selected']=np.arange(len(chosen))<8192;meta.to_parquet(HERE/'inputs/fit_roster.parquet',index=False)
    # Reuse an already internal roster, never use outer development to select a checkpoint.
    ii=np.load(R39/'inputs/internal_indices.npy');internal=np.load(R34/'inputs/internal_ids.npy')[ii]
    for a,b in [(chosen,internal),(chosen,np.load(R34/'inputs/development_ids.npy'))]:
        for field in ('key','identity_group','scaffold_group'):assert not set(ids.iloc[a][field])&set(ids.iloc[b][field])
    for n in ('internal_indices','internal_ids','internal_pairs','internal_bounds'):
        np.save(HERE/f'inputs/{n}.npy',np.load(R39/f'inputs/{n}.npy'))
    feature=loadz(R39/'inputs/internal_candidates.npz');table=pd.read_parquet(R35/'catalogue/representations.parquet')
    formulas={int(k):v for k,v in read(R41/'formula_cache.json').items()};new=0
    for i in np.unique(feature['rep_ids']):
        if int(i) not in formulas:
            formulas[int(i)]=rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(table.iloc[int(i)].smiles));new+=1
    same=[]
    for q,i in enumerate(internal):
        lo,hi=feature['offsets'][q:q+2];same.extend(formulas[int(r)]==ids.iloc[i].formula for r in feature['rep_ids'][lo:hi])
    np.savez_compressed(HERE/'inputs/internal_candidates.npz',**feature,same_formula=np.array(same,bool))
    pairs=np.load(R34/'inputs/train_pairs.npy',mmap_mode='r');negatives=np.load(R34/'inputs/train_negatives.npy',mmap_mode='r');mol=np.load(R32/'data/molecule.npy',mmap_mode='r');lengths=np.diff(np.load(R32/'data/offsets.npy',mmap_mode='r'))
    active=np.array(read(R34/'inputs/target_statistics.json')['fp_active'],bool);steps=[];matched=0
    for e in range(4):
        ix=np.flatnonzero(np.isin(mol[pairs[e,:,0]],chosen));p=pairs[e,ix];target=mol[p[:,0]];assert len(p)==16384 and np.array_equal(target,mol[p[:,1]])
        n=np.full((len(p),8),-1,np.int32);focus=np.empty((len(p),512),np.uint8);random=np.empty_like(focus)
        rng=np.random.default_rng(42042+e)
        for j,i in enumerate(target):
            nn=nearest[int(i)];old=negatives[e,ix[j]];rest=old[(old>=0)&(old!=nn)];seq=np.r_[nn,rest][:8];n[j,:len(seq)]=seq
            y=np.unpackbits(fp[i]).astype(bool);mask=np.unpackbits(fp[i]^fp[nn]).astype(bool)&active
            random_mask=np.zeros(4096,bool)
            for value in (False,True):
                count=int((mask&(y==value)).sum());pool=np.flatnonzero(active&(y==value))
                random_mask[rng.choice(pool,count,replace=False)]=True
                assert int((random_mask&(y==value)).sum())==count
            assert mask.any();focus[j]=np.packbits(mask);random[j]=np.packbits(random_mask);matched+=1
        assert (role[n[n>=0]]==0).all() and (role[target]==0).all()
        for j,i in enumerate(target):assert all(ids.iloc[int(v)].formula==ids.iloc[int(i)].formula for v in n[j] if v>=0)
        b=boundaries(p,lengths);steps.append(len(b)-1)
        for name,x in [('pairs',p),('ids',target),('negatives',n),('focus',focus),('random',random),('bounds',b)]:np.save(HERE/f'inputs/train_{e}_{name}.npy',x)
        log('PREPARED_EPOCH',epoch=e+1,steps=steps[-1])
    cfg=dict(seed=42042,arms=list(ARMS),epochs=4,ranking_weight=.1,ranking_temperature=10.,extra_weight=.25,
        optimizer=dict(lr=5e-5,weight_decay=.01,foreach=False),min_lr=1e-5,warmup=.05,clip=1.,cpu_threads=1,gpu_gib=6,
        checkpoint_steps=500,max_training_hours=4,external_alpha=.20,
        selection='max_internal_public_same_formula_MRR; open>=initial-.01; epoch0 allowed',
        gate=dict(min_mrr_delta=.005,ci_lower_positive=True,max_open_mrr_drop=.01,max_open_top1_drop=.01))
    save(HERE/'config.json',cfg)
    report=dict(status='PREPARED',utc=utc(),seconds=time.monotonic()-start,total_steps=sum(steps),steps_by_epoch=steps,
        fit_identities=16384,internal_identities=len(internal),views_per_arm=131072,
        hard_similarity_quantiles=np.quantile([sim[i] for i in hard],[0,.25,.5,.75,1]).tolist(),
        random_similarity_quantiles=np.quantile([sim[i] for i in other],[0,.25,.5,.75,1]).tolist(),
        rare=int(meta.rare.sum()),matched_masks_checked=matched,new_internal_formula_calculations=new,
        source_checkpoint_sha256=sha(R34/'models/pretrained_best_internal.pt'),sealed_reserves_read=False)
    save(HERE/'prepared.json',report);state('PREPARED_PENDING_SMOKE',active_process=False,pid=None);log('PREPARED',**report)
if __name__=='__main__':main()
