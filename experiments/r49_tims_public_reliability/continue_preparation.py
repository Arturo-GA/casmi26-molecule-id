"""Resume committed candidate rows; reuse extracted queries and all prepared tables."""
import sys,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r49_common import *
import pandas as pd,pyarrow as pa
from rdkit import RDLogger,rdBase
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')

def main():
    assert not (HERE/'PREPARED.json').exists();disk();start=time.monotonic();repair=read(HERE/'OPERATIONAL_REPAIR.json');done=repair['resume_committed_rows'];assert repair['predictions_empty'] and not any((HERE/'predictions').iterdir())
    for name,h in repair['prepared_files'].items():assert sha(HERE/'inputs'/name)==h,name
    for p,h in read(HERE/'PANEL_FREEZE.json')['files'].items():
        source=ROOT/p
        if source==HERE/'r49_common.py':source=HERE/'checks/state_write_issue/r49_common.py'
        assert sha(source)==h,p
    public=R48/'cache/public_bundle';long=R48/'cache/public0480/ours_bundle';cfg=read(public/'config.json');held=HERE/'cache/best_validation_model.pt'
    assert sha(held)=='969d13443fcf168eae1e00e56a8e0ae87dcb16f337cb6dbac959e7cd218f089c' and rdBase.rdkitVersion=='2026.03.3'
    for name,h in read(R48/'PUBLIC_MODEL_PINS.json').items():assert sha(public/name)==h
    assert sha(long/'final_model.pt')=='c08d2101154d057890de088be63834eb622468892a3b842512fdc5a65e02ff46'
    spec=importlib.util.spec_from_file_location('r49_public_features_resumed',public/'features.py');feat=importlib.util.module_from_spec(spec);spec.loader.exec_module(feat)
    catalogue=pd.read_parquet(R35/'catalogue/representations.parquet');candidates=pd.read_parquet(HERE/'inputs/candidates.parquet');unique=np.unique(candidates.representation_index);smiles=read(HERE/'inputs/unique_smiles.json');assert len(smiles)==len(unique)
    partial=HERE/'inputs/candidate_fingerprints.incomplete.npy';out=np.load(partial,mmap_mode='r+');assert list(out.shape)==repair['shape'];assert hashlib.sha256(np.asarray(out[:done]).tobytes()).hexdigest()==repair['prefix_sha256']
    old_smiles=read(R48/'inputs/public_candidate_smiles.json');oldfp=np.load(R48/'inputs/public_candidate_fps.npy',mmap_mode='r');oldmap={s:i for i,s in enumerate(old_smiles)};old_keys=pd.concat([pd.read_parquet(R48/f'inputs/{p}_candidates.parquet',columns=['smiles','metric_key']) for p in ('external','fixture')]);oldkeys=dict(zip(old_keys.smiles.astype(str),old_keys.metric_key.astype(str)))
    reusable=[s in oldmap and oldkeys.get(s)==str(catalogue.iloc[rid].key) for rid,s in zip(unique,smiles)];reused=sum(reusable[:done])
    for j in (0,done//2,done-1):np.testing.assert_array_equal(out[j],np.packbits(feat.structure(smiles[j],cfg['fp_bits'])[-1]))
    state('CONTINUING_PUBLIC_FINGERPRINTS',active_process=True,pid=os.getpid(),structures_done=done,structures_total=len(unique))
    for j in range(done,len(unique)):
        rid=unique[j];s=smiles[j]
        if reusable[j]:out[j]=oldfp[oldmap[s]];reused+=1
        else:
            key,_,_,_,bits=feat.structure(s,cfg['fp_bits']);assert key==str(catalogue.iloc[rid].key);out[j]=np.packbits(bits)
        if (j+1)%500==0:
            out.flush();save(HERE/'checks/fingerprint_progress.json',dict(utc=utc(),committed_rows=j+1,total=len(unique)))
            state('CONTINUING_PUBLIC_FINGERPRINTS',active_process=True,pid=os.getpid(),structures_done=j+1,structures_total=len(unique),eta_minutes=(time.monotonic()-start)/(j+1-done)*(len(unique)-j-1)/60)
    out.flush();del out;os.replace(partial,HERE/'inputs/candidate_fingerprints.npy')
    # Regenerate tiny model-input arrays from already exported query-only records;
    # no reread of train.parquet or chemical canonicalization of committed rows.
    view=loadz(R47/'inputs/views.npz');selected=np.load(HERE/'inputs/selected_outer_indices.npy');raw=pd.read_parquet(HERE/'inputs/source_query_records.parquet').to_dict('records');roster=pd.read_parquet(HERE/'inputs/evaluation_roster.parquet');weights=loadz(HERE/'inputs/view_weights.npz');original=loadz(R47/'predictions/weights.npz');arrays={k:[] for k in ('peaks','lengths','meta','adduct','query','source_row','source_weight_position')};cursor=0;offsets=[0];dropped=[]
    for outer in selected:
        lo,hi=view['offsets'][outer:outer+2];records=[]
        for slot in range(hi-lo):
            row=raw[cursor+slot];x,n=feat.peaks(row['ms2_mzs'],row['ms2_normalized_intensities'],row['precursor_mz'],cfg['max_peaks']);m,a=feat.metadata(row['precursor_mz'],row['adduct'],row['ionization_mode'],row['collision_energy_ev']);assert m[2]==1 and 'tims' in str(row['instrument_type']).lower()
            if n<cfg['min_peaks']:dropped.append(dict(outer=int(outer),source_row=int(row['row_id']),reason='min_peaks'));continue
            records.append((slot,x,n,m,a,int(row['row_id'])))
        cursor+=hi-lo
        if int(outer) not in set(roster.outer_index):assert len(records)<2;continue
        q=len(offsets)-1;assert int(roster.outer_index.iloc[q])==outer;slots=[r[0] for r in records];vl=offsets[-1];vh=vl+len(records)
        for name in weights:
            expected=original[name][outer,slots].astype(float);expected/=expected.sum();np.testing.assert_array_equal(expected,weights[name][vl:vh])
        for slot,x,n,m,a,rid in records:
            for k,v in [('peaks',x),('lengths',n),('meta',m),('adduct',a),('query',q),('source_row',rid),('source_weight_position',int(lo+slot))]:arrays[k].append(v)
        offsets.append(vh)
    f=loadz(R36/'features/development.npz');kept=roster.outer_index.to_numpy(np.int64);counts=np.array([f['offsets'][q+1]-f['offsets'][q] for q in kept]);candidate_offsets=np.r_[0,np.cumsum(counts)];assert candidate_offsets[-1]==len(candidates)
    arrays={k:np.array(v) for k,v in arrays.items()};np.savez_compressed(HERE/'inputs/queries.npz',**arrays,query_ids=np.array([f'R49Q{i:04d}' for i in range(len(kept))]),outer_indices=kept,view_offsets=np.array(offsets),candidate_offsets=candidate_offsets,fp_indices=candidates.fp_index.to_numpy(np.int64))
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.ps1'))+[HERE/'PROTOCOL.txt',HERE/'PANEL_FREEZE.json',HERE/'OPERATIONAL_REPAIR.json']+list((HERE/'inputs').glob('*'))+[held]
    paths += [public/n for n in ('features.py','model.py','config.json','final_model.pt')]+[long/'final_model.pt',R47/'predictions/weights.npz',R47/'predictions/features.npy',R47/'inputs/views.npz',R46/'SELECTION_FREEZE.json',R46/'selector_model.py',R46/'panel.py',R46/'common.py']
    for arm in read(R46/'SELECTION_FREEZE.json')['arms'].values():
        for item in arm['models'].values():paths.append(ROOT/item['path'])
    paths += [R35/'catalogue/representations.parquet',R36/'features/development.npz',ROOT/'data/train.parquet']
    save(HERE/'RUN_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in paths},no_outcome_selection=True,sealed_read=False,operational_repair='OPERATIONAL_REPAIR.json'))
    result=dict(utc=utc(),queries=len(kept),spectra=len(arrays['query']),candidates=len(candidates),unique_representations=len(unique),fingerprints_reused=reused,committed_rows_reused=done,query_extraction_reused=True,discarded_records=dropped,seconds=time.monotonic()-start,sealed_read=False,query_outcomes_read=False)
    save(HERE/'PREPARED.json',result);state('READY_FOR_INFERENCE',active_process=False,pid=None);log('PREPARED',**result)

if __name__=='__main__':main()
