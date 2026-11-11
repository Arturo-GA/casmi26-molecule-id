import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r47_common import *
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'prepared.json').exists();start=time.monotonic();disk();state('PREPARING',active_process=True,pid=os.getpid())
    for n in ('inputs','predictions','evaluation','checks','cache'):(HERE/n).mkdir(exist_ok=True)
    review=read(R46/'COMPLETED_REVIEW.json');assert review['scientific_status']=='LEARNED_MULTIVIEW_PASSES_DEVELOPMENT_B'
    assert sha(R46/'RESULTS.json')==review['result_sha256'] and sha(R46/'SELECTION_FREEZE.json')==review['selection_sha256']
    selection=read(R46/'SELECTION_FREEZE.json');assert selection['winner']=='context'
    save(HERE/'SELECTION_COPY.json',selection)
    ids=np.load(R34/'inputs/development_ids.npy');pairs=np.load(R34/'inputs/development_pairs.npy');assert len(ids)==4096
    mol=np.load(R32/'data/molecule.npy',mmap_mode='r');assert np.array_equal(mol[pairs[:,0]],ids) and np.array_equal(mol[pairs[:,1]],ids)
    roles=np.load(R34/'inputs/identity_role.npy');assert (roles[ids]!=0).all()
    ident=pd.read_parquet(R32/'data/training_identities.parquet',columns=['key','identity_group','scaffold_group'])
    fit=np.load(R34/'inputs/fit_ids.npy');internal=np.load(R34/'inputs/internal_ids.npy')
    for col in ident:
        assert not set(ident.iloc[ids][col])&set(ident.iloc[fit][col])
        assert not set(ident.iloc[ids][col])&set(ident.iloc[internal][col])
    md=pd.read_parquet(R32/'data/packed_metadata.parquet',columns=['signature','adduct','instrument','ce_mean','ce_min','ce_max']);a={c:md[c].to_numpy() for c in md}
    available=np.flatnonzero(np.isin(mol,ids));by={int(k):v.row.to_numpy() for k,v in pd.DataFrame(dict(row=available,mol=mol[available])).groupby('mol')}
    def condition(r):return (int(a['adduct'][r]),int(a['instrument'][r]),float(a['ce_mean'][r]),float(a['ce_min'][r]),float(a['ce_max'][r]))
    rows=[];offsets=[0];original=[];pair_slots=[];tims=[]
    for q,i in enumerate(ids):
        chosen=list(dict.fromkeys(pairs[q].tolist()));old=len(chosen);allowed=set(a['instrument'][chosen]);limit=old+4
        candidates=sorted([int(r) for r in by[int(i)] if r not in chosen and a['instrument'][r] in allowed],key=lambda r:hashlib.sha256(('R44|'+str(a['signature'][r])).encode()).hexdigest())
        seen={condition(r) for r in chosen}
        for r in candidates:
            if len(chosen)>=limit:break
            c=condition(r)
            if c not in seen:chosen.append(r);seen.add(c)
        for r in candidates:
            if len(chosen)>=limit:break
            if r not in chosen:chosen.append(r)
        assert len(chosen)<=6 and len(set(chosen))==len(chosen) and np.all(mol[chosen]==i)
        pair_slots.append([offsets[-1]+chosen.index(int(r)) for r in pairs[q]])
        rows.extend(chosen);offsets.append(len(rows));original.append(old);tims.append(allowed=={1})
    np.savez_compressed(HERE/'inputs/views.npz',query_indices=np.arange(len(ids)),identity_indices=ids,rows=np.array(rows,np.int64),offsets=np.array(offsets),original_count=np.array(original),pair_slots=np.array(pair_slots),tims=np.array(tims))
    md.iloc[rows].reset_index(drop=True).to_parquet(HERE/'inputs/observed_metadata.parquet',index=False)
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.ps1'))+[HERE/'PROTOCOL.txt',HERE/'SELECTION_COPY.json',HERE/'inputs/views.npz',HERE/'inputs/observed_metadata.parquet',R46/'SELECTION_FREEZE.json']
    paths += [R46/name for name in ('selector_model.py','common.py','panel.py','TRAINING_FREEZE.json','RESULTS.json','COMPLETED_REVIEW.json')]
    for arm,record in selection['arms'].items():
        for seed,m in record['models'].items():
            p=ROOT/m['path'];assert sha(p)==m['sha256'];paths.append(p)
    paths += [R34/'models/pretrained_best_internal.pt',R34/'config.json',R34/'runtime.py',R34/'r34_common.py',R34/'inputs/target_statistics.json',R34/'inputs/identity_role.npy',R34/'evaluation/development/best_internal_pretrained_logits.npy',R42/'learning.py',R42/'r42_common.py',R42/'prepared.json',R32/'foundation_model.py',R32/'training_io.py']
    paths += [R32/'data'/name for name in ('spectra.npy','offsets.npy','conditions.npy','adduct.npy','instrument.npy','molecule.npy','training_identities.parquet')]
    paths += [R36/'features/development.npz',R35/'catalogue/fingerprints.npy',R35/'ranking/identity_keys.json',R36/'evaluation/development/results.json']
    assert disk()-len(rows)*4442*4/1024**3>=20
    save(HERE/'INPUT_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in paths},selections_locked_before_prediction=True,sealed_read=False))
    counts=np.diff(offsets);report=dict(utc=utc(),queries=len(ids),spectra=len(rows),queries_with_added=int((counts>original).sum()),tims_queries=int(sum(tims)),
        views_histogram={str(i):int((counts==i).sum()) for i in np.unique(counts)},split_audit='zero key/identity_group/scaffold overlaps with R34 fit or internal',
        seconds=time.monotonic()-start,source_encoder_sha256=sha(R34/'models/pretrained_best_internal.pt'),no_fitting=True,sealed_read=False)
    save(HERE/'prepared.json',report);state('READY_FOR_INFERENCE',active_process=False,pid=None);log('PREPARED',**report)

if __name__=='__main__':main()
