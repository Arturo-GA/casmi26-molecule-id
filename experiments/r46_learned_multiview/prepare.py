import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
def main():
    assert not (HERE/'prepared.json').exists();start=time.monotonic();disk();state('PREPARING_FIT_VIEWS',active_process=True,pid=os.getpid())
    for n in ('inputs','cache','checks','models','evaluation'):(HERE/n).mkdir(exist_ok=True)
    assert read(R45/'COMPLETED_REVIEW.json')['scientific_status']=='MULTIVIEW_REPLICATED_ON_B'
    chosen=np.load(R39/'inputs/fit_ids.npy');mol=np.load(R32/'data/molecule.npy',mmap_mode='r');roles=np.load(R34/'inputs/identity_role.npy');assert len(chosen)==32768 and (roles[chosen]==0).all()
    p0=np.load(R34/'inputs/train_pairs.npy',mmap_mode='r')[0];n0=np.load(R34/'inputs/train_negatives.npy',mmap_mode='r')[0];ix=np.flatnonzero(np.isin(mol[p0[:,0]],chosen));pairs=p0[ix];ids=mol[pairs[:,0]]
    assert np.array_equal(np.sort(ids),np.sort(chosen)) and np.array_equal(ids,mol[pairs[:,1]])
    negatives=n0[ix];assert (roles[negatives[negatives>=0]]==0).all()
    md=pd.read_parquet(R32/'data/packed_metadata.parquet',columns=['signature','adduct','instrument','ce_mean','ce_min','ce_max']);a={c:md[c].to_numpy() for c in md}
    rowids=np.flatnonzero(np.isin(mol,ids));by={int(k):v.row.to_numpy() for k,v in pd.DataFrame(dict(row=rowids,mol=mol[rowids])).groupby('mol')}
    def condition(r):return (int(a['adduct'][r]),int(a['instrument'][r]),float(a['ce_mean'][r]),float(a['ce_min'][r]),float(a['ce_max'][r]))
    rows=[];offsets=[0];oldcount=[];pairslots=[]
    for q,i in enumerate(ids):
        selected=list(dict.fromkeys(pairs[q].tolist()));old=len(selected);allowed=set(a['instrument'][selected]);limit=old+4
        candidates=sorted([int(r) for r in by[int(i)] if r not in selected and a['instrument'][r] in allowed],key=lambda r:hashlib.sha256(('R44|'+str(a['signature'][r])).encode()).hexdigest())
        seen={condition(r) for r in selected}
        for r in candidates:
            if len(selected)>=limit:break
            c=condition(r)
            if c not in seen:selected.append(r);seen.add(c)
        for r in candidates:
            if len(selected)>=limit:break
            if r not in selected:selected.append(r)
        assert len(selected)<=6 and len(set(selected))==len(selected) and np.all(mol[selected]==i)
        pairslots.append([offsets[-1]+selected.index(int(r)) for r in pairs[q]]);rows.extend(selected);oldcount.append(old);offsets.append(len(rows))
        if (q+1)%8192==0:log('PREPARE_FIT_PROGRESS',identities=q+1,spectra=len(rows))
    views=dict(rows=np.array(rows,np.int64),offsets=np.array(offsets,np.int64),original_count=np.array(oldcount,np.int64),pair_slots=np.array(pairslots,np.int64),identity_indices=np.array(ids,np.int64),negatives=np.array(negatives,np.int32))
    np.savez_compressed(HERE/'inputs/fit_views.npz',**views)
    meta=pd.read_parquet(R32/'data/training_identities.parquet',columns=['key','identity_group','scaffold_group','rare']).iloc[ids];meta.to_parquet(HERE/'inputs/fit_roster.parquet',index=False)
    validation={}
    for panel,source in [('A',R44),('B',R45)]:
        v=loadz(source/'inputs/views.npz');held=pd.read_parquet(R32/'data/training_identities.parquet',columns=['key','identity_group','scaffold_group']).iloc[v['identity_indices']]
        for col in held:assert not set(meta[col])&set(held[col]),col
        validation[panel]=dict(source=source.relative_to(ROOT).as_posix(),queries=len(v['query_indices']),views=source.joinpath('inputs/views.npz').relative_to(ROOT).as_posix(),
          logits=(source/'predictions/spectral_logits.npy').relative_to(ROOT).as_posix(),representations=(source/'predictions/features.npy').relative_to(ROOT).as_posix())
    estimated=len(rows)*(4096+346)*4/1024**3;assert disk()-estimated>=20
    report=dict(status='PREPARED_FIT_CACHE',utc=utc(),seconds=time.monotonic()-start,fit_identities=len(ids),spectra=len(rows),rare=int(meta.rare.sum()),
      estimated_output_gib=estimated,validation=validation,source_checkpoint_sha256=sha(R34/'models/pretrained_best_internal.pt'),sealed_reserves_read=False,
      selection='existing R39 hash-fit32768; R34epoch0pairs and negatives; unchanged R44 extra-view policy')
    save(HERE/'prepared.json',report)
    paths=list(HERE.glob('*.py'))+[HERE/'TRAINING_PLAN.txt',HERE/'inputs/fit_views.npz',HERE/'inputs/fit_roster.parquet',HERE/'prepared.json',
      R34/'models/pretrained_best_internal.pt',R34/'config.json',R34/'runtime.py',R34/'r34_common.py',R34/'inputs/target_statistics.json',R34/'inputs/identity_role.npy',
      R42/'learning.py',R42/'r42_common.py',R42/'prepared.json',R32/'foundation_model.py',R32/'training_io.py']
    paths += [R32/'data'/n for n in ('spectra.npy','offsets.npy','conditions.npy','adduct.npy','instrument.npy','molecule.npy','fingerprints_train.npy','properties_train.npy')]
    for source in (R44,R45):paths += [source/n for n in ('inputs/views.npz','predictions/spectral_logits.npy','predictions/features.npy','COMPLETED_REVIEW.json')]
    save(HERE/'ENCODER_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in paths},no_new_weights=True))
    state('READY_FOR_FROZEN_ENCODER',active_process=False,pid=None);log('PREPARED',**report)
if __name__=='__main__':main()
