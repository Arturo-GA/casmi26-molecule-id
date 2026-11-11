"""CPU-only public featurization, fixed candidate retrieval and measurement alignment."""
import sys,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r49_common import *
import pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from rdkit import RDLogger,rdBase
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
COLS=['ms2_mzs','ms2_normalized_intensities','adduct','ionization_mode','instrument_type','precursor_mz','collision_energy_ev']

def main():
    assert not (HERE/'PREPARED.json').exists();start=time.monotonic();disk();state('PREPARING_PUBLIC_INPUTS',active_process=True,pid=os.getpid())
    frozen=read(HERE/'PANEL_FREEZE.json')
    for p,h in frozen['files'].items():assert sha(ROOT/p)==h,p
    held=HERE/'cache/best_validation_model.pt';assert sha(held)=='969d13443fcf168eae1e00e56a8e0ae87dcb16f337cb6dbac959e7cd218f089c'
    public=R48/'cache/public_bundle';long=R48/'cache/public0480/ours_bundle'
    for name,h in read(R48/'PUBLIC_MODEL_PINS.json').items():assert sha(public/name)==h,name
    assert sha(long/'final_model.pt')=='c08d2101154d057890de088be63834eb622468892a3b842512fdc5a65e02ff46'
    assert rdBase.rdkitVersion=='2026.03.3';cfg=read(public/'config.json')
    spec=importlib.util.spec_from_file_location('r49_public_features',public/'features.py');feat=importlib.util.module_from_spec(spec);spec.loader.exec_module(feat)
    view=loadz(R47/'inputs/views.npz');selected=np.load(HERE/'inputs/selected_outer_indices.npy');weights=loadz(R47/'predictions/weights.npz')
    md=pd.read_parquet(R32/'data/packed_metadata.parquet',columns=['row_id','ce_known','ce_mean','precursor_mz','instrument'])
    source_positions=np.concatenate([np.arange(view['offsets'][q],view['offsets'][q+1]) for q in selected])
    packed_rows=view['rows'][source_positions];source_rows=md.iloc[packed_rows].row_id.to_numpy(np.int64);assert len(np.unique(source_rows))==len(source_rows)
    wanted=set(map(int,source_rows));found={};pf=pq.ParquetFile(ROOT/'data/train.parquet');offset=0
    for group in range(pf.num_row_groups):
        n=pf.metadata.row_group(group).num_rows;take=sorted(r for r in wanted if offset<=r<offset+n)
        if take:
            t=pf.read_row_group(group,columns=COLS,use_threads=False).take(pa.array([r-offset for r in take],type=pa.int64()))
            found.update(zip(take,t.to_pylist()))
        offset+=n
    assert len(found)==len(wanted);raw=[dict(row_id=int(r),**found[int(r)]) for r in source_rows]
    pq.write_table(pa.Table.from_pylist(raw),HERE/'inputs/source_query_records.parquet')
    qarrays={k:[] for k in ('peaks','lengths','meta','adduct','query','source_row','source_weight_position')};dropped=[];kept_queries=[];vw={k:[] for k in weights};offsets=[0]
    cursor=0
    for panel_index,outer in enumerate(selected):
        lo,hi=view['offsets'][outer:outer+2];records=[]
        for slot in range(hi-lo):
            row=raw[cursor+slot];x,n=feat.peaks(row['ms2_mzs'],row['ms2_normalized_intensities'],row['precursor_mz'],cfg['max_peaks'])
            m,a=feat.metadata(row['precursor_mz'],row['adduct'],row['ionization_mode'],row['collision_energy_ev'])
            assert m[2]==1 and 'tims' in str(row['instrument_type']).lower();assert abs(float(m[1])-float(md.iloc[packed_rows[cursor+slot]].ce_mean)/100)<1e-6
            if n<cfg['min_peaks']:dropped.append(dict(outer=int(outer),source_row=int(row['row_id']),reason='min_peaks'));continue
            records.append((slot,x,n,m,a,int(row['row_id'])))
        cursor+=hi-lo
        if len(records)<2:
            dropped.append(dict(outer=int(outer),reason='fewer_than_two_public_records'));continue
        q=len(kept_queries);kept_queries.append(int(outer));slots=[r[0] for r in records]
        for name in weights:
            w=np.asarray(weights[name][outer,slots],float);w/=w.sum();vw[name].extend(w.tolist())
        for slot,x,n,m,a,rid in records:
            for k,v in [('peaks',x),('lengths',n),('meta',m),('adduct',a),('query',q),('source_row',rid),('source_weight_position',int(lo+slot))]:qarrays[k].append(v)
        offsets.append(offsets[-1]+len(records))
    assert len(kept_queries)>=200;kept_queries=np.array(kept_queries,np.int64)
    np.savez_compressed(HERE/'inputs/view_weights.npz',**{k:np.asarray(v,float) for k,v in vw.items()})
    frame=pd.read_parquet(HERE/'inputs/panel_roster.parquet');frame=frame.set_index('outer_index',drop=False).loc[kept_queries].reset_index(drop=True);frame.to_parquet(HERE/'inputs/evaluation_roster.parquet',index=False)
    f=loadz(R36/'features/development.npz');ix=np.concatenate([np.arange(f['offsets'][q],f['offsets'][q+1]) for q in kept_queries]);repids=f['rep_ids'][ix];unique=np.unique(repids)
    catalogue=pd.read_parquet(R35/'catalogue/representations.parquet');identity_keys=np.asarray(read(R35/'ranking/identity_keys.json'),dtype=str)
    assert np.array_equal(catalogue.iloc[repids].key.to_numpy(str),identity_keys[f['keys'][ix]])
    candidates=catalogue.iloc[repids].copy().reset_index(drop=True);candidates['representation_index']=repids;candidates['source_candidate_row']=ix;candidates['fp_index']=np.searchsorted(unique,repids)
    counts=np.array([f['offsets'][q+1]-f['offsets'][q] for q in kept_queries]);candidate_offsets=np.r_[0,np.cumsum(counts)]
    candidates.to_parquet(HERE/'inputs/candidates.parquet',index=False)
    allsmiles=catalogue.iloc[unique].smiles.astype(str).tolist();save(HERE/'inputs/unique_smiles.json',allsmiles)
    old_smiles=read(R48/'inputs/public_candidate_smiles.json');oldfp=np.load(R48/'inputs/public_candidate_fps.npy',mmap_mode='r');oldmap={s:i for i,s in enumerate(old_smiles)}
    old_keys=pd.concat([pd.read_parquet(R48/f'inputs/{p}_candidates.parquet',columns=['smiles','metric_key']) for p in ('external','fixture')]);oldkeys=dict(zip(old_keys.smiles.astype(str),old_keys.metric_key.astype(str)))
    partial=HERE/'inputs/candidate_fingerprints.incomplete.npy';assert not partial.exists();out=np.lib.format.open_memmap(partial,mode='w+',dtype=np.uint8,shape=(len(unique),cfg['fp_bits']//8));reused=0
    begin_fp=time.monotonic()
    for j,(rid,s) in enumerate(zip(unique,allsmiles)):
        expected=str(catalogue.iloc[rid].key)
        if s in oldmap and oldkeys.get(s)==expected:out[j]=oldfp[oldmap[s]];reused+=1
        else:
            key,_,_,_,bits=feat.structure(s,cfg['fp_bits']);assert key==expected,('canonical metric key mismatch',int(rid));out[j]=np.packbits(bits)
        if (j+1)%500==0:
            out.flush();state('PREPARING_PUBLIC_FINGERPRINTS',active_process=True,pid=os.getpid(),structures_done=j+1,structures_total=len(unique),eta_minutes=(time.monotonic()-begin_fp)/(j+1)*(len(unique)-j-1)/60)
    out.flush();del out;os.replace(partial,HERE/'inputs/candidate_fingerprints.npy')
    arrays={k:np.array(v) for k,v in qarrays.items()};np.savez_compressed(HERE/'inputs/queries.npz',**arrays,query_ids=np.array([f'R49Q{i:04d}' for i in range(len(kept_queries))]),outer_indices=kept_queries,view_offsets=np.array(offsets),candidate_offsets=candidate_offsets,fp_indices=np.searchsorted(unique,repids))
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.ps1'))+[HERE/'PROTOCOL.txt',HERE/'PANEL_FREEZE.json']+list((HERE/'inputs').glob('*'))+[held]
    paths += [public/n for n in ('features.py','model.py','config.json','final_model.pt')]+[long/'final_model.pt',R47/'predictions/weights.npz',R47/'predictions/features.npy',R47/'inputs/views.npz',R46/'SELECTION_FREEZE.json',R46/'selector_model.py',R46/'panel.py',R46/'common.py']
    for arm in read(R46/'SELECTION_FREEZE.json')['arms'].values():
        for item in arm['models'].values():paths.append(ROOT/item['path'])
    paths += [R35/'catalogue/representations.parquet',R36/'features/development.npz',ROOT/'data/train.parquet']
    save(HERE/'RUN_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in paths},no_outcome_selection=True,sealed_read=False))
    report=dict(utc=utc(),queries=len(kept_queries),spectra=len(arrays['query']),candidates=len(repids),unique_representations=len(unique),fingerprints_reused=reused,discarded_records=dropped,seconds=time.monotonic()-start,source_query_columns=COLS,heldout_checkpoint_sha256=sha(held),sealed_read=False,query_outcomes_read=False)
    save(HERE/'PREPARED.json',report);state('READY_FOR_INFERENCE',active_process=False,pid=None);log('PREPARED',**report)

if __name__=='__main__':main()
