"""Prepare fixed training candidates and open validation pools; CPU1, no model fitting."""
import sys,importlib.util,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r51_common import *
import pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from rdkit import RDLogger,rdBase
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
COLS=['ms2_mzs','ms2_normalized_intensities','adduct','ionization_mode','instrument_type','precursor_mz','collision_energy_ev']

def main():
    assert not (HERE/'PREPARED.json').exists();start=time.monotonic();disk();state('PREPARING_TARGET_OBJECTIVE_DATA',active_process=True,pid=os.getpid())
    for name in ('inputs','cache','checks','models','evaluation'):(HERE/name).mkdir(exist_ok=True)
    assert read(R50/'COMPLETED_REVIEW.json')['result_sha256']==sha(R50/'RESULTS.json');assert read(R50/'RESULTS.json')['status']=='TARGET_SCORER_SELECTOR_FEASIBLE'
    ident=pd.read_parquet(R32/'data/training_identities.parquet');md=pd.read_parquet(R32/'data/packed_metadata.parquet',columns=['row_id','ce_known','ce_mean','instrument']);f=loadz(R36/'features/internal.npz');catalogue=pd.read_parquet(R35/'catalogue/representations.parquet');neg=np.load(R46/'inputs/fit_negatives_alias_filtered.npy');recipes=read(R50/'RESULTS.json')['fit_feasibility'];records={};candidate_parts=[];all_rows=[];panels={}
    for name in ('fit','A','B'):
        roster=pd.read_parquet(R50/f'{name}_eligible_roster.parquet');views=loadz(ROOT/recipes[name]['source_views'])
        if name=='fit':roster=roster[(neg[roster.source_query_index]>=0).any(1)].reset_index(drop=True);assert len(roster)==1883
        roster.to_parquet(HERE/f'inputs/{name}_roster.parquet',index=False);query_rows=[];source_positions=[];voff=[0];coff=[0];parts=[]
        for q,row in enumerate(roster.itertuples(index=False)):
            sq=int(row.source_query_index);vl,vh=views['offsets'][sq:sq+2];source_positions.extend(range(vl,vh));query_rows.extend(views['rows'][vl:vh].tolist());voff.append(len(query_rows))
            if name=='fit':
                true=int(views['identity_indices'][sq]);n=neg[sq];ids=np.r_[true,n[n>=0]];assert len(ids)>1
                assert all(ident.iloc[i].identity_group!=ident.iloc[true].identity_group for i in ids[1:])
                cand=ident.iloc[ids][['smiles','key']].copy().reset_index(drop=True);cand['training_identity_index']=ids
            else:
                original=int(views['query_indices'][sq]);lo,hi=f['offsets'][original:original+2];cand=catalogue.iloc[f['rep_ids'][lo:hi]][['smiles','key']].copy().reset_index(drop=True);cand['training_identity_index']=-1
            cand['query_index']=q;parts.append(cand);coff.append(coff[-1]+len(cand))
        candidates=pd.concat(parts,ignore_index=True);candidates.to_parquet(HERE/f'inputs/{name}_candidates.parquet',index=False);candidate_parts.append(candidates)
        query_rows=np.array(query_rows,np.int64);source_positions=np.array(source_positions,np.int64);source_rows=md.iloc[query_rows].row_id.to_numpy(np.int64);assert md.iloc[query_rows].ce_known.astype(bool).all() and (md.iloc[query_rows].instrument==1).all()
        feature_path=R46/('cache/fit_features.npy' if name=='fit' else f'cache/{name}_features.npy');features=np.load(feature_path,mmap_mode='r');np.save(HERE/f'inputs/{name}_features.npy',np.asarray(features[source_positions],np.float32));assert features.shape[1]==346
        np.savez_compressed(HERE/f'inputs/{name}_layout.npz',source_rows=source_rows,source_feature_positions=source_positions,view_offsets=np.array(voff),candidate_offsets=np.array(coff),source_query_indices=roster.source_query_index.to_numpy(np.int64))
        all_rows.extend(source_rows.tolist());panels[name]=dict(queries=len(roster),spectra=len(source_rows),candidates=len(candidates),features_source=str(feature_path.relative_to(ROOT)))
    wanted=set(map(int,all_rows));pf=pq.ParquetFile(ROOT/'data/train.parquet');offset=0
    for group in range(pf.num_row_groups):
        n=pf.metadata.row_group(group).num_rows;take=sorted(r for r in wanted if offset<=r<offset+n)
        if take:records.update(zip(take,pf.read_row_group(group,columns=COLS,use_threads=False).take(pa.array([r-offset for r in take],type=pa.int64())).to_pylist()))
        offset+=n
    assert len(records)==len(wanted)
    public=R48/'cache/public_bundle';cfg=read(public/'config.json');assert rdBase.rdkitVersion=='2026.03.3'
    spec=importlib.util.spec_from_file_location('r51_public_features',public/'features.py');feat=importlib.util.module_from_spec(spec);spec.loader.exec_module(feat)
    all_candidates=pd.concat(candidate_parts,ignore_index=True);distinct=all_candidates.drop_duplicates('smiles').sort_values('smiles').reset_index(drop=True);assert distinct.smiles.nunique()==len(distinct);sindex={s:i for i,s in enumerate(distinct.smiles)};distinct.to_parquet(HERE/'inputs/unique_candidates.parquet',index=False)
    for name in ('fit','A','B'):
        layout=loadz(HERE/f'inputs/{name}_layout.npz');arrays={k:[] for k in ('peaks','lengths','meta','adduct')}
        for rid in layout['source_rows']:
            r=records[int(rid)];x,n=feat.peaks(r['ms2_mzs'],r['ms2_normalized_intensities'],r['precursor_mz'],cfg['max_peaks']);assert n>=cfg['min_peaks'],('unusable source',name,int(rid));m,a=feat.metadata(r['precursor_mz'],r['adduct'],r['ionization_mode'],r['collision_energy_ev']);assert m[2]==1
            for k,v in [('peaks',x),('lengths',n),('meta',m),('adduct',a)]:arrays[k].append(v)
        c=pd.read_parquet(HERE/f'inputs/{name}_candidates.parquet');np.savez_compressed(HERE/f'inputs/{name}_queries.npz',**{k:np.array(v) for k,v in arrays.items()},view_offsets=layout['view_offsets'],candidate_offsets=layout['candidate_offsets'],fp_indices=np.array([sindex[s] for s in c.smiles],np.int64))
    # Reuse already verified public fingerprints by exact SMILES AND metric key.
    oldsmiles=read(R49/'inputs/unique_smiles.json');oldfps=np.load(R49/'inputs/candidate_fingerprints.npy',mmap_mode='r');oldc=pd.read_parquet(R49/'inputs/candidates.parquet');oldkeys=dict(zip(oldc.smiles.astype(str),oldc.key.astype(str)));oldmap={s:i for i,s in enumerate(oldsmiles)}
    partial=HERE/'inputs/public_fingerprints.incomplete.npy';assert not partial.exists();out=np.lib.format.open_memmap(partial,mode='w+',dtype=np.uint8,shape=(len(distinct),256));reused=0;fpstart=time.monotonic()
    for i,row in enumerate(distinct.itertuples(index=False)):
        if row.smiles in oldmap and oldkeys.get(row.smiles)==row.key:out[i]=oldfps[oldmap[row.smiles]];reused+=1
        else:
            key,_,_,_,bits=feat.structure(row.smiles,cfg['fp_bits']);assert key==row.key;out[i]=np.packbits(bits)
        if (i+1)%500==0:
            out.flush();save(HERE/'checks/fingerprint_progress.json',dict(utc=utc(),committed_rows=i+1,total=len(distinct)));state('PREPARING_PUBLIC_FINGERPRINTS',active_process=True,pid=os.getpid(),structures_done=i+1,structures_total=len(distinct),eta_minutes=(time.monotonic()-fpstart)/(i+1)*(len(distinct)-i-1)/60)
    out.flush();del out;os.replace(partial,HERE/'inputs/public_fingerprints.npy')
    # Matched own-objective control, using EXACT same candidate identities/views.
    fitc=pd.read_parquet(HERE/'inputs/fit_candidates.parquet');layout=loadz(HERE/'inputs/fit_layout.npz');logits=np.load(R46/'cache/fit_logits.npy',mmap_mode='r');fp=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r');raw=[];raw_offsets=[0]
    for q in range(panels['fit']['queries']):
        vl,vh=layout['view_offsets'][q:q+2];cl,ch=layout['candidate_offsets'][q:q+2];ids=fitc.training_identity_index.iloc[cl:ch].to_numpy(np.int64);bits=np.unpackbits(fp[ids],axis=1).astype(float);values=np.asarray(logits[layout['source_feature_positions'][vl:vh]],float)@bits.T/10
        raw.append(values.ravel());raw_offsets.append(raw_offsets[-1]+values.size)
    np.savez_compressed(HERE/'inputs/fit_own_scores.npz',raw=np.concatenate(raw),offsets=np.array(raw_offsets))
    paths=[HERE/'PROTOCOL.txt',HERE/'prepare.py',HERE/'r51_common.py',R49/'r49_common.py',R50/'RESULTS.json',R50/'COMPLETED_REVIEW.json',R46/'SELECTION_FREEZE.json']+list((HERE/'inputs').glob('*'))
    paths += [public/n for n in ('features.py','model.py','config.json')]+[R49/'cache/best_validation_model.pt',R46/'inputs/fit_negatives_alias_filtered.npy',ROOT/'data/train.parquet']
    for name in ('fit','A','B'):paths += [R50/f'{name}_eligible_roster.parquet',ROOT/recipes[name]['source_views'],ROOT/panels[name]['features_source']]
    save(HERE/'INPUT_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in paths},sealed_read=False))
    result=dict(utc=utc(),status='DATA_READY_FOR_PUBLIC_SCORE_CACHE',panels=panels,unique_structures=len(distinct),fingerprints_reused=reused,seconds=time.monotonic()-start,fit_queries_without_negatives_excluded=171,no_new_weights=True,sealed_read=False)
    save(HERE/'PREPARED.json',result);state('READY_FOR_PUBLIC_SCORE_CACHE',active_process=False,pid=None,structures_done=len(distinct),structures_total=len(distinct),eta_minutes=0);log('PREPARED',**result)

if __name__=='__main__':
    try:main()
    except BaseException as ex:state('PREPARATION_ERROR_NEEDS_INSPECTION',active_process=False,pid=None,error=repr(ex),traceback=traceback.format_exc());raise
