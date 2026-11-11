import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r44_common import *
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
def main():
    assert not (HERE/'prepared.json').exists();start=time.monotonic();state('PREPARING',active_process=True,pid=os.getpid());assert shutil.disk_usage(ROOT).free/1024**3>=20
    for n in ('inputs','predictions','evaluation','checks','cache'):(HERE/n).mkdir(exist_ok=True)
    roster=pd.read_parquet(R36/'inputs/internal_roster.parquet',columns=['selection_part']);qs=np.flatnonzero(roster.selection_part.to_numpy()==1);assert len(qs)==2001
    mids=np.load(R34/'inputs/internal_ids.npy')[qs];pairs=np.load(R34/'inputs/internal_pairs.npy')[qs]
    mol=np.load(R32/'data/molecule.npy',mmap_mode='r');assert np.array_equal(mol[pairs[:,0]],mids) and np.array_equal(mol[pairs[:,1]],mids)
    md=pd.read_parquet(R32/'data/packed_metadata.parquet',columns=['signature','adduct','instrument','ce_mean','ce_min','ce_max'])
    rows=np.flatnonzero(np.isin(mol,mids));by={int(k):g.row.to_numpy() for k,g in pd.DataFrame(dict(row=rows,mol=mol[rows])).groupby('mol')}
    def signature(i):
        r=md.iloc[int(i)];return (int(r.adduct),int(r.instrument),float(r.ce_mean),float(r.ce_min),float(r.ce_max))
    allrows=[];offsets=[0];original_count=[];pair_slots=[];tims=[]
    for q,i in enumerate(mids):
        chosen=list(dict.fromkeys(pairs[q].tolist()));norig=len(chosen);allowed=set(md.iloc[chosen].instrument.tolist());limit=norig+4
        candidates=sorted([int(r) for r in by[int(i)] if r not in chosen and md.iloc[int(r)].instrument in allowed],key=lambda r:hashlib.sha256(('R44|'+str(md.iloc[r].signature)).encode()).hexdigest())
        used={signature(r) for r in chosen}
        for r in candidates:
            if len(chosen)>=limit:break
            s=signature(r)
            if s not in used:chosen.append(r);used.add(s)
        for r in candidates:
            if len(chosen)>=limit:break
            if r not in chosen:chosen.append(r)
        assert len(chosen)<=6 and len(set(chosen))==len(chosen) and np.all(mol[chosen]==i)
        pair_slots.append([offsets[-1]+chosen.index(int(r)) for r in pairs[q]])
        allrows.extend(chosen);offsets.append(len(allrows));original_count.append(norig);tims.append(allowed=={1})
    np.savez_compressed(HERE/'inputs/views.npz',query_indices=qs,identity_indices=mids,rows=np.array(allrows,np.int64),offsets=np.array(offsets),pair_slots=np.array(pair_slots),original_count=np.array(original_count),tims=np.array(tims))
    selected=md.iloc[allrows].reset_index(drop=True);selected.to_parquet(HERE/'inputs/observed_metadata.parquet',index=False)
    cfg=dict(seed=44044,max_additional=4,max_views=6,mass_weight=16,logit_replay_tolerance=.002,cpu_threads=1,gpu_cap_gib=6,source_checkpoint_sha256=sha(R34/'models/pretrained_best_internal.pt'))
    save(HERE/'config.json',cfg)
    paths=list(HERE.glob('*.py'))+[HERE/'PROTOCOL.txt',HERE/'config.json',HERE/'inputs/views.npz',HERE/'inputs/observed_metadata.parquet',R34/'models/pretrained_best_internal.pt',
        R42/'learning.py',R42/'r42_common.py',R42/'prepared.json',R34/'runtime.py',R34/'r34_common.py',R34/'config.json',R34/'inputs/target_statistics.json',R34/'inputs/identity_role.npy',
        R32/'foundation_model.py',R32/'training_io.py']
    paths += [R32/'data'/n for n in ('spectra.npy','offsets.npy','conditions.npy','adduct.npy','instrument.npy','molecule.npy','fingerprints_train.npy','properties_train.npy')]
    paths += [R34/'evaluation/internal/epoch08_pretrained_logits.npy',R36/'features/internal.npz',R35/'catalogue/fingerprints.npy']
    save(HERE/'INPUT_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in paths},reads_query_answers=False))
    counts=np.diff(offsets);additional=counts-np.array(original_count)
    result=dict(status='PREPARED',utc=utc(),seconds=time.monotonic()-start,queries=len(qs),spectra=len(allrows),extra_spectra=int(additional.sum()),
        queries_with_added=int((additional>0).sum()),targetlike_with_added=int(((additional>0)&np.array(tims)).sum()),views_histogram={str(i):int((counts==i).sum()) for i in np.unique(counts)},
        query_answers_read=False,sealed_read=False,source='allowed R32 records, R36 preexisting B only')
    save(HERE/'prepared.json',result);state('READY_FOR_GPU',active_process=False,pid=None);log('PREPARED',**result)
if __name__=='__main__':main()
