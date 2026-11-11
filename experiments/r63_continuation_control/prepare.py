"""Prepare a matched historical-policy versus mass-policy continuation."""
import sys,os,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;R63=HERE.parent/'r63_matched_rivals_pilot'
sys.path.insert(0,str(R63))
import common as c
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
sys.path.append(str(c.R35))
from retrieval import SHIFTS,window

def main():
    began=time.monotonic();assert not(HERE/'PREPARED.json').exists();c.disk()
    p=c.read(R63/'PREPARED.json')
    for n,h in p['source_pins'].items():assert c.sha(c.ROOT/n)==h,n
    for n,h in p['input_pins'].items():assert c.sha(R63/'inputs'/n)==h,n
    meta=pd.read_parquet(c.R32/'data/training_identities.parquet')
    roles=np.load(c.R34/'inputs/identity_role.npy');fit=np.flatnonzero(roles==0)
    group=meta.identity_group.to_numpy();key=meta.key.to_numpy();formula=meta.formula.to_numpy();mass=meta.mass.to_numpy()
    fp=np.load(c.R32/'data/fingerprints_train.npy',mmap_mode='r');mol=np.load(c.R32/'data/molecule.npy',mmap_mode='r')
    pairs=np.load(R63/'inputs/train_pairs.npy');ids=mol[pairs[:,0]]
    archived_pairs=np.load(c.R34/'inputs/train_pairs.npy',mmap_mode='r')[0]
    archived_neg=np.load(c.R34/'inputs/train_negatives.npy',mmap_mode='r')[0]
    positions={tuple(map(int,p)):i for i,p in enumerate(archived_pairs)}
    negfit=meta.iloc[fit].sort_values('key').drop_duplicates('identity_group').index.to_numpy()
    order=negfit[np.argsort(mass[negfit],kind='stable')];masses=mass[order]
    obs=pd.read_parquet(c.R32/'data/packed_metadata.parquet',columns=['precursor_mz','adduct'])
    prec=obs.precursor_mz.to_numpy()[pairs];ad=obs.adduct.to_numpy()[pairs]
    shift=np.array([SHIFTS[a] for a in c.read(c.R32/'target_contract.json')['adducts']]);neutral=prec-shift[ad]
    rng=np.random.default_rng(63065);K=8;arms=('legacy8','mass8')
    candidates={a:np.full((len(ids),9),-1,np.int32) for a in arms};positive={a:np.zeros(len(ids),np.int64) for a in arms}
    audit=dict(archived_alias_removed=0,archived_fp_equal_removed=0,archived_duplicate_removed=0,
               archived_valid_rivals_truncated_for_count_match=0,zero_rival_queries=0,different_sets=0,negative_presentations_per_arm=0)
    counts=[]
    for i,q in enumerate(ids):
        old=np.asarray(archived_neg[positions[tuple(map(int,pairs[i]))]]);old=old[old>=0]
        safe=[];seen=set()
        for n in old:
            assert roles[n]==0 and formula[n]==formula[q]
            if group[n]==group[q] or key[n]==key[q]:audit['archived_alias_removed']+=1;continue
            if np.array_equal(fp[n],fp[q]):audit['archived_fp_equal_removed']+=1;continue
            if group[n] in seen:audit['archived_duplicate_removed']+=1;continue
            safe.append(n);seen.add(group[n])
        pool=window(masses,order,neutral[i],prec[i],20)
        pool=pool[(group[pool]!=group[q]) & (key[pool]!=key[q])]
        pool=pool[~np.all(fp[pool]==fp[q],axis=1)]
        n=min(K,len(safe),len(pool));legacy=np.array(safe[:n],int);random=rng.choice(pool,n,replace=False)
        audit['archived_valid_rivals_truncated_for_count_match']+=len(safe)-n
        audit['zero_rival_queries']+=int(n==0);audit['different_sets']+=int(set(legacy)!=set(random))
        audit['negative_presentations_per_arm']+=n;counts.append(n)
        for a,neg in [('legacy8',legacy),('mass8',random)]:
            x=np.r_[q,neg];perm=rng.permutation(len(x));candidates[a][i,:len(x)]=x[perm];positive[a][i]=int(np.flatnonzero(perm==0)[0])
            assert len(set(group[x]))==len(x) and len(set(key[x]))==len(x)
            assert (roles[x]==0).all() and not np.any(np.all(fp[neg]==fp[q],axis=1))
            if a=='legacy8':assert np.all(formula[neg]==formula[q])
            else:
                ppm=np.min(abs(mass[neg,None]-neutral[i])/prec[i]*1e6,axis=1) if n else np.array([])
                assert np.all(ppm<=20.0000001)
    assert np.array_equal((candidates['legacy8']>=0).sum(1),(candidates['mass8']>=0).sum(1))
    assert len(np.unique(ids))==len(ids) and (roles[ids]==0).all()
    for col in ('key','identity_group','scaffold_group'):
        assert not set(meta.iloc[fit][col]) & set(meta.iloc[np.flatnonzero(roles>0)][col])
    out=HERE/'inputs';out.mkdir(exist_ok=True)
    for a in arms:
        np.save(out/f'{a}_candidates.npy',candidates[a]);np.save(out/f'{a}_positive.npy',positive[a])
    cfg=c.read(R63/'config.json');cfg.update(arms=list(arms),ranking_negatives=8,selection='fixed_step2400_no_selection',training_policy='matched_legacy8_vs_mass8')
    c.save(HERE/'config.json',cfg)
    sources=[HERE/'PROTOCOL.txt',Path(__file__),HERE/'config.json',R63/'gpu.py',R63/'common.py',R63/'evaluate.py',R63/'transfer_run.py',R63/'transfer_evaluate.py',R63/'PREPARED.json',R63/'TRAINING_COMPLETE.json',c.R34/'inputs/train_negatives.npy',c.R34/'runtime.py']
    sourcepins=dict(p['source_pins']);sourcepins.update({str(path.relative_to(c.ROOT)):c.sha(path) for path in sources})
    result=dict(status='PASS_MATCHED_INPUT_AUDIT',utc=c.utc(),seconds=time.monotonic()-began,queries=len(ids),steps=2400,views_per_arm=2*len(ids),
        audit=audit,count_quantiles=np.quantile(counts,[0,.25,.5,.75,1]).tolist(),
        legacy_policy_sanitized=True,matched_candidate_counts=True,no_reserved_reads=True,
        source_pins=sourcepins,r63_input_pins=p['input_pins'],input_pins={path.name:c.sha(path) for path in out.iterdir()})
    c.save(HERE/'PREPARED.json',result);print({k:v for k,v in result.items() if not k.endswith('pins')},flush=True)
if __name__=='__main__':main()
