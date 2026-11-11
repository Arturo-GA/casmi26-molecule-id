"""Freeze panels by metadata, pack fit/development only, hash confirmation by custodian."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import collections,struct,traceback
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
DATA=HERE/'data'

def choose_panel(frame,n):
    chosen=[];used=set();groups=collections.Counter()
    def add(candidates,limit):
        count=0
        for r in candidates.sort_values('hash_order').itertuples():
            if r.molecule_index in used or groups[r.scaffold_group]>=4:continue
            chosen.append(int(r.molecule_index));used.add(r.molecule_index);groups[r.scaffold_group]+=1;count+=1
            if count>=limit or len(chosen)>=n:break
    add(frame[frame.close],min(256,n//4))
    add(frame[frame.rare],min(128,n//8))
    add(frame,n-len(chosen))
    return chosen

def main():
    start=time.monotonic();assert not (HERE/'prepared_manifest.json').exists()
    census=read(HERE/'census.json');assert census['status']=='METADATA_CENSUS_COMPLETE'
    for name,digest in census['files'].items():assert sha(HERE/name)==digest,name
    with (HERE/'PREPARE.lock').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),utc=utc()),f)
    state('PREPARING_PANELS',active_process=True,pid=os.getpid());check_disk()
    structures=pd.read_parquet(DATA/'structures.parquet').set_index('molecule_index',drop=False)
    meta=pd.read_parquet(DATA/'eligible_metadata.parquet');fp=np.load(DATA/'fingerprints.npy',mmap_mode='r')
    available=structures.loc[np.sort(meta.molecule_index.unique())].copy()
    pop=np.array([i.bit_count() for i in range(256)],np.uint8);ones=pop[fp].sum(1)
    close=set();neighbors={};pairs=0
    for _,g in available.groupby(['role','formula','scaffold_group'],sort=True):
        if len(g)<2:continue
        ids=g.molecule_index.to_numpy();bits=fp[ids];ident=g.identity_group.to_numpy()
        for i in range(len(ids)):
            inter=pop[bits&bits[i]].sum(1);den=ones[ids]+ones[ids[i]]-inter
            sims=inter/np.maximum(den,1);good=np.flatnonzero((sims>=.65)&(ident!=ident[i]))
            if len(good):
                idx=int(ids[i]);close.add(idx);pairs+=len(good)
                neighbors[str(idx)]=[int(ids[j]) for j in sorted(good,key=lambda j:(-sims[j],h('rival:'+str(ids[j]))))[:32]]
    available['close']=available.molecule_index.isin(close)
    available['hash_order']=available.key.map(lambda k:h('panel:'+k))
    dev=choose_panel(available[available.role=='development'],4096)
    conf=choose_panel(available[available.role=='confirmation'],1024)
    assert len(dev)>=1000 and len(conf)>=500
    selected_ids=set(available.loc[available.role=='fit','molecule_index'])|set(dev)|set(conf)
    selected=meta[meta.molecule_index.isin(selected_ids)].copy()
    selected['hash_order']=selected.row_id.map(lambda rid:h('spectrum:'+str(rid)))
    selected['ce_bucket']=selected.ce_mean.round(1)
    selected=selected.sort_values('hash_order')
    selected['condition_rank']=selected.groupby(['molecule_index','adduct','instrument','ce_bucket','ce_count']).cumcount()
    selected=selected[selected.condition_rank<2].sort_values(['condition_rank','hash_order']).groupby('molecule_index',sort=False).head(24)
    selected=selected.sort_values('row_id').reset_index(drop=True)
    # Full confirmation partition is hashed only for duplicate exclusion, never used for training.
    protected=meta[meta.role==2].copy()
    all_required=meta[meta.row_id.isin(set(selected.row_id)|set(protected.row_id))].sort_values('row_id').copy()
    (HERE/'sealed').mkdir(exist_ok=True)
    structures.loc[conf].to_parquet(HERE/'sealed/confirmation_identities.parquet',index=False)
    selected[selected.role==2].to_parquet(HERE/'sealed/confirmation_rows.parquet',index=False)
    structures.loc[dev].to_parquet(DATA/'development_identities.parquet',index=False)
    save(DATA/'development_close_neighbors.json',{str(i):neighbors.get(str(i),[]) for i in dev})
    save(HERE/'panel_freeze.json',dict(utc=utc(),code_sha256=sha(Path(__file__)),census_sha256=sha(HERE/'census.json'),
         fit_identities=int((available.role=='fit').sum()),development=len(dev),confirmation=len(conf),
         close_threshold=.65,close_fingerprint='Morgan4096 radius2',close_directed_pairs=pairs,
         development_close=sum(i in close for i in dev),confirmation_close=sum(i in close for i in conf),
         development_rare=int(available.loc[dev,'rare'].sum()),confirmation_rare=int(available.loc[conf,'rare'].sum()),
         maximum_queries_per_scaffold=4,records_selected=len(selected),protected_records_hashed=len(protected),
         max_records_per_identity=24,max_records_per_condition=2,
         selected_ids_sha256=hashlib.sha256(np.asarray(sorted(selected_ids),np.int64).tobytes()).hexdigest(),
         confirmation_files={p.name:sha(p) for p in (HERE/'sealed').iterdir()},
         prediction_selection=False,confirmation_labels_used_for_fitting=False,
         confirmation_hash_only=True,reserved_R21_R22_R27_read=False))
    print('PANELS',json.dumps({k:v for k,v in read(HERE/'panel_freeze.json').items() if k not in ('confirmation_files','selected_ids_sha256')}),flush=True)
    selected.to_parquet(DATA/'selection_metadata.parquet',index=False)
    all_required=all_required.set_index('row_id',drop=False)
    wanted=all_required.index.to_numpy();wanted_set=set(wanted);selected_set=set(selected.row_id)
    # Metadata lookup includes no target features in the eventual predictor inputs.
    metadata=all_required.to_dict('index');protected_hashes=set();rows=[];count=collections.Counter();peak_offset=0
    temp=DATA/'packing_peaks.tmp.bin';assert not temp.exists()
    pf=pq.ParquetFile(ROOT/'data/train.parquet');raw_offset=0
    with temp.open('wb') as output:
        for batch in pf.iter_batches(batch_size=8192,columns=['ms2_mzs','ms2_normalized_intensities','ionization_mode'],use_threads=False):
            lo=np.searchsorted(wanted,raw_offset);hi=np.searchsorted(wanted,raw_offset+len(batch))
            take=wanted[lo:hi]-raw_offset
            if len(take):
                b=batch.take(pa.array(take)).to_pydict()
                for rel,mz,it,mode in zip(take,b['ms2_mzs'],b['ms2_normalized_intensities'],b['ionization_mode']):
                    rid=raw_offset+int(rel);r=metadata[rid];x=np.asarray(mz,float);y=np.asarray(it,float)
                    if len(x)!=len(y):count['unaligned_arrays']+=1;continue
                    expected='negative' if int(r['adduct'])>=6 else 'positive'
                    if str(mode).lower() not in (expected,'pos' if expected=='positive' else 'neg','+' if expected=='positive' else '-','none',''):
                        count['polarity_disagrees']+=1;continue
                    good=np.isfinite(x)&np.isfinite(y)&(x>0)&(y>0);count['invalid_peaks_removed']+=int((~good).sum())
                    x=x[good];y=y[good]
                    if len(x):
                        x,inv=np.unique(x,return_inverse=True);y=np.bincount(inv,weights=y);y/=y.max()
                    if len(x)<5:count['less_than_5_clean_peaks']+=1;continue
                    values=np.column_stack([x,y]).astype('<f4')
                    # Conservative duplicate identity: normalized spectrum + mass/adduct.
                    signature=hashlib.sha256(np.round(values,6).tobytes()+struct.pack('<fB',r['precursor_mz'],int(r['adduct']))).hexdigest()
                    if int(r['role'])==2:
                        protected_hashes.add(signature);count['confirmation_hashes_processed']+=1;continue
                    if rid not in selected_set:continue
                    values.tofile(output)
                    rows.append(dict(r,signature=signature,peak_start=peak_offset,peaks=len(values)))
                    peak_offset+=len(values)
            raw_offset+=len(batch)
            if raw_offset%262144==0:
                check_disk();state('PACKING_SPECTRA',active_process=True,pid=os.getpid(),raw_rows=raw_offset,kept_records=len(rows),seconds=time.monotonic()-start)
                print('RAW_ROWS',raw_offset,'records',len(rows),'peaks',peak_offset,'seconds',round(time.monotonic()-start,1),flush=True)
    (HERE/'checks').mkdir(exist_ok=True)
    np.save(HERE/'checks/protected_spectral_hashes.npy',np.array(sorted(protected_hashes),dtype='S64'))
    packed=pd.DataFrame(rows)
    # Eliminate entire identities with protected overlap or ambiguous identical inputs.
    protected_molecules=set(packed.loc[packed.signature.isin(protected_hashes),'molecule_index'])
    amb=packed.groupby('signature').molecule_index.nunique();ambiguous=set(amb[amb>1].index)
    ambiguous_molecules=set(packed.loc[packed.signature.isin(ambiguous),'molecule_index'])
    devhash=set(packed.loc[packed.role==1,'signature'])
    crossdev=set(packed.loc[(packed.role==0)&packed.signature.isin(devhash),'molecule_index'])
    remove=protected_molecules|ambiguous_molecules|crossdev
    before=len(packed);packed=packed[~packed.molecule_index.isin(remove)].copy()
    packed['hash_order']=packed.row_id.map(lambda rid:h('dedup:'+str(rid)))
    packed=packed.sort_values('hash_order').drop_duplicates(['molecule_index','signature']).sort_values('row_id').reset_index(drop=True)
    assert not set(packed.signature)&protected_hashes
    assert not set(packed.loc[packed.role==0,'signature'])&set(packed.loc[packed.role==1,'signature'])
    assert (packed.role<2).all()
    final_ids=np.sort(packed.molecule_index.unique());localid={int(x):i for i,x in enumerate(final_ids)}
    offsets=np.r_[0,np.cumsum(packed.peaks.to_numpy(dtype=np.int64))]
    output=np.lib.format.open_memmap(DATA/'spectra.npy',mode='w+',dtype='<f4',shape=(int(offsets[-1]),2))
    staging=np.memmap(temp,dtype='<f4',mode='r',shape=(peak_offset,2))
    for i,r in enumerate(packed.itertuples()):output[offsets[i]:offsets[i+1]]=staging[r.peak_start:r.peak_start+r.peaks]
    output.flush();del output,staging
    # Known disposable staging file inside this experiment only; source data are preserved.
    assert temp.resolve().parent==DATA.resolve();temp.unlink()
    conditions=np.column_stack([packed.precursor_mz/1500,packed.ce_mean/100,(packed.ce_max-packed.ce_min)/100,
                                packed.ce_known.astype(float),packed.ce_count/3,np.where(packed.adduct<6,1.,-1.)]).astype(np.float32)
    arrays=dict(offsets=offsets,conditions=conditions,adduct=packed.adduct.to_numpy(np.int64),instrument=packed.instrument.to_numpy(np.int64),
                molecule=np.array([localid[int(v)] for v in packed.molecule_index],np.int64),role=packed.role.to_numpy(np.int8),
                row_id=packed.row_id.to_numpy(np.int64),fingerprints_train=fp[final_ids],
                properties_train=np.load(DATA/'properties.npy',mmap_mode='r')[final_ids])
    for name,value in arrays.items():np.save(DATA/(name+'.npy'),value,allow_pickle=False)
    stats_ids=final_ids[structures.loc[final_ids,'role'].to_numpy()=='fit'];target=np.load(DATA/'properties.npy',mmap_mode='r')[stats_ids]
    transformed=np.log1p(target);mean=transformed.mean(0);std=transformed.std(0)
    bit_frequency=np.unpackbits(fp[stats_ids],axis=1).mean(0)
    save(DATA/'fit_statistics.json',dict(property_mean=mean.tolist(),property_std=np.maximum(std,.05).tolist(),
          property_active=(std>1e-6).tolist(),fingerprint_frequency=bit_frequency.tolist(),fit_identities=len(stats_ids)))
    structures.loc[final_ids].to_parquet(DATA/'training_identities.parquet',index=False)
    packed.drop(columns=['peak_start','hash_order']).to_parquet(DATA/'packed_metadata.parquet',index=False)
    sizes=np.diff(offsets);counts={}
    for role,code in [('fit',0),('development',1)]:
        sub=packed[packed.role==code];ss=structures.loc[np.sort(sub.molecule_index.unique())]
        counts[role]=dict(spectra=len(sub),identities=len(ss),scaffolds=ss.scaffold_group.nunique(),rare_identities=int(ss.rare.sum()),
                         close_identities=int(ss.molecule_index.isin(close).sum()))
    assert counts['fit']['identities']>=50000 and counts['development']['identities']>=1000
    training_files=[DATA/(n+'.npy') for n in ['spectra',*arrays.keys()]]+[DATA/'fit_statistics.json',DATA/'training_identities.parquet',DATA/'packed_metadata.parquet']
    result=dict(status='PREPARED_PENDING_INDEPENDENT_AUDIT',utc=utc(),seconds=time.monotonic()-start,counts=counts,
      raw_selected_records=before,final_records=len(packed),total_peaks=int(offsets[-1]),peak_quantiles=np.quantile(sizes,[.5,.9,.99,1]).tolist(),
      cleaning=dict(count),excluded_identities=dict(protected_overlap=len(protected_molecules),ambiguous_content=len(ambiguous_molecules),
      fit_development_overlap=len(crossdev),union=len(remove)),all_valid_peaks_preserved=True,
      confirmation_spectra_processed_only_for_hash=True,confirmation_in_training_files=False,reserved_R21_R22_R27_read=False,
      no_training_or_predictions=True,files={p.relative_to(HERE).as_posix():sha(p) for p in training_files},
      code={p.name:sha(p) for p in [Path(__file__),HERE/'common.py',HERE/'PROTOCOL.txt',HERE/'PREPARATION_AMENDMENT.txt']},
      panel_freeze_sha256=sha(HERE/'panel_freeze.json'),free_disk_gib=check_disk())
    result['protected_hashes_sha256']=sha(HERE/'checks/protected_spectral_hashes.npy')
    save(HERE/'prepared_manifest.json',result);state(result['status'],active_process=False,seconds=result['seconds'])
    print(json.dumps({k:v for k,v in result.items() if k not in ('files','code')},indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:state('PREPARE_ERROR',active_process=False,error=repr(e),traceback=traceback.format_exc());raise
