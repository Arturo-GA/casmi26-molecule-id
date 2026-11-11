"""Select records using metadata and content hashes, before any spectral comparison."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import hashlib,itertools,json,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import pyarrow as pa,pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'results'
CONDITION=['ingest_lib','instrument_type','adduct','ionization_mode','ce_key','molecular_formula']
IDENTITY=CONDITION+['normalized_smiles','metric_key']
SOURCES=['enveda-180','riken','massbank','mona','msdial','spectraverse']
def h(x):return hashlib.sha256(('R24:'+str(x)).encode()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def file_sha(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):d.update(b)
    return d.hexdigest()
def canonical(mz,it):
    mz=np.asarray(mz,float);it=np.asarray(it,float)
    assert len(mz)==len(it)
    ok=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0);mz=mz[ok];it=it[ok]
    order=np.argsort(mz,kind='stable');mz=mz[order];it=it[order]
    if not len(mz):return mz,it,''
    u,ix=np.unique(mz,return_index=True);it=np.add.reduceat(it,ix);mz=u
    raw_hash=hashlib.sha256(np.column_stack([np.round(mz,6),np.round(it/it.max(),6)]).astype('<f8').tobytes()).hexdigest()
    return mz,it/it.sum(),raw_hash
def main():
    start=time.monotonic();f=pd.read_parquet(HERE/'metadata_eligible.parquet')
    assert not (HERE/'prepared_manifest.json').exists(),'Already prepared: do not silently reselect'
    save(HERE/'protocol_freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=file_sha(HERE/'PROTOCOL.txt'),
         prepare_sha256=file_sha(Path(__file__)),survey_sha256=file_sha(OUT/'survey.json'),spectral_scores_computed=False))
    eligible=f[f.ingest_lib.isin(SOURCES)].copy()
    sizes=eligible.groupby(IDENTITY).size().rename('records').reset_index()
    repeated=sizes[sizes.records>=2].drop(columns='records')
    repeated_rows=eligible.merge(repeated,on=IDENTITY,how='inner',validate='many_to_one')
    # Full metadata pool for three-energy paired isomer diagnostic; one structural
    # representative per metric key, chosen by hash before spectra are loaded.
    b=eligible[(eligible.ingest_lib=='enveda-180')&(eligible.adduct=='[M+H]+')&eligible.ce_key.isin([20.,40.,60.])]
    gcols=['molecular_formula','metric_key','normalized_smiles']
    complete=b.groupby(gcols).ce_key.nunique().reset_index(name='energies')
    complete=complete[complete.energies==3].copy();complete['order']=complete.normalized_smiles.map(h)
    complete=complete.sort_values('order').drop_duplicates('metric_key')
    possible=[]
    for formula,sub in complete.groupby('molecular_formula'):
        keys=sorted(sub.metric_key)
        if len(keys)<2:continue
        rng=np.random.default_rng(int(h(formula)[:16],16));chosen=set()
        limit=min(3,len(keys)*(len(keys)-1)//2)
        while len(chosen)<limit:
            pair=tuple(sorted(rng.choice(len(keys),2,replace=False)));chosen.add(pair)
        for a,z in sorted(chosen):possible.append(dict(formula=formula,key_a=keys[a],key_b=keys[z],order=h(formula+'|'+keys[a]+'|'+keys[z])))
    broad=sorted(possible,key=lambda x:x['order'])[:10000]
    chosen_keys={r[k] for r in broad for k in ('key_a','key_b')}
    complete=complete[complete.metric_key.isin(chosen_keys)]
    b=b.merge(complete[gcols],on=gcols,validate='many_to_one')
    # Choose record by original row hash, without seeing its spectrum or difficulty.
    b['row_order']=b.row_id.map(h);b=b.sort_values('row_order').drop_duplicates(['metric_key','ce_key'])
    chosen=set(repeated_rows.row_id)|set(b.row_id)
    meta=f[f.row_id.isin(chosen)].set_index('row_id')
    rows=[];offset=0;pf=pq.ParquetFile(ROOT/'data/train.parquet')
    print('SELECTED',len(chosen),'rows; repeats',len(repeated_rows),'broad_pairs',len(broad),flush=True)
    for batch in pf.iter_batches(batch_size=16384,columns=['ms2_mzs','ms2_normalized_intensities'],use_threads=False):
        indexes=[j for j in range(len(batch)) if offset+j in chosen]
        if indexes:
            values=batch.take(pa.array(indexes)).to_pydict()
            for j,mz,it in zip(indexes,values['ms2_mzs'],values['ms2_normalized_intensities']):
                rid=offset+j; info=meta.loc[rid];mz,it,digest=canonical(mz,it)
                keep=(mz>=10)&(mz<float(info.precursor_mz)-1.5);cm=mz[keep];ci=it[keep]
                if len(ci):
                    keep=ci>=.001*ci.max();cm=cm[keep];ci=ci[keep];ci=ci/ci.sum()
                rows.append(dict(row_id=rid,raw_mz=mz,raw_it=it,mz=cm,it=ci,raw_hash=digest,clean_peaks=len(cm),
                                 precursor_fraction=float(it[mz>=float(info.precursor_mz)-1.5].sum())))
        offset+=len(batch)
        if offset%524288==0:print('SCAN',offset,'records, kept',len(rows),'seconds',round(time.monotonic()-start,1),flush=True)
    assert len(rows)==len(chosen)
    spectra=pd.DataFrame(rows).merge(meta.reset_index(),on='row_id',validate='one_to_one')
    spectra.to_parquet(HERE/'spectra_selected.parquet',index=False)
    repeated_rows=repeated_rows.merge(spectra[['row_id','raw_hash','clean_peaks']],on='row_id',validate='one_to_one')
    repeated_rows=repeated_rows[repeated_rows.clean_peaks>=5].copy()
    counts=repeated_rows.groupby(CONDITION+['raw_hash']).metric_key.nunique()
    collisions=counts[counts>1].reset_index()[CONDITION+['raw_hash']]
    repeated_rows=repeated_rows.merge(collisions.assign(collision=True),on=CONDITION+['raw_hash'],how='left',validate='many_to_one')
    collision_rows=int(repeated_rows.collision.fillna(False).sum())
    safe=repeated_rows[repeated_rows.collision.isna()].copy()
    safe['content_order']=safe.raw_hash.map(h)
    safe=safe.sort_values(['content_order','row_id']).drop_duplicates(IDENTITY+['raw_hash'])
    counts=safe.groupby(IDENTITY).size().reset_index(name='n')
    valid=counts[counts.n>=2].copy();valid['smiles_order']=valid.normalized_smiles.map(h)
    valid=valid.sort_values('smiles_order').drop_duplicates(CONDITION+['metric_key'])
    safe=safe.merge(valid[IDENTITY],on=IDENTITY,validate='many_to_one')
    selected_pairs=safe.sort_values(['content_order','row_id']).groupby(IDENTITY,sort=True).head(2)
    groups=[];positives=[]
    for condition,sub in selected_pairs.groupby(CONDITION,sort=True):
        info=dict(zip(CONDITION,condition));bykey={str(k):sorted(g.row_id.tolist(),key=lambda r:h(str(spectra.loc[spectra.row_id==r,'raw_hash'].iloc[0]))) for k,g in sub.groupby('metric_key')}
        # All clean within-identity repetitions can calibrate measurement variation,
        # including formulas lacking a second repeated isomer.
        for key,ids in bykey.items():
            assert len(ids)==2
            positives.append(dict(**info,key=key,rows=ids))
        if len(bykey)<2:continue
        keys=sorted(bykey,key=h)[:32]
        groups.append(dict(group_id=h(condition)[:20],**info,keys=keys,rows=[bykey[k] for k in keys],
                           split='calibration' if int(h(info['molecular_formula'])[:8],16)%10<3 else 'evaluation'))
    broad_rows={(r.metric_key,float(r.ce_key)):int(r.row_id) for r in b.itertuples()}
    spectral_index=spectra.set_index('row_id')
    broad_valid=[];broad_invalid=0;broad_collisions=0
    for pair in broad:
        ra=[broad_rows[(pair['key_a'],ce)] for ce in (20.,40.,60.)];rb=[broad_rows[(pair['key_b'],ce)] for ce in (20.,40.,60.)]
        if any(int(spectral_index.loc[r,'clean_peaks'])<5 for r in ra+rb):broad_invalid+=1;continue
        identical=any(spectral_index.loc[a,'raw_hash']==spectral_index.loc[b,'raw_hash'] for a,b in zip(ra,rb))
        broad_collisions+=int(identical)
        broad_valid.append(dict(**pair,rows_a=ra,rows_b=rb,raw_collision=identical))
    save(HERE/'replicate_groups.json',groups);save(HERE/'replicate_positive_pairs.json',positives);save(HERE/'broad_pairs.json',broad_valid)
    counts=[]
    for source in SOURCES:
        gg=[g for g in groups if g['ingest_lib']==source];pp=[p for p in positives if p['ingest_lib']==source]
        counts.append(dict(source=source,groups=len(gg),formulas=len({g['molecular_formula'] for g in gg}),
                           metric_identities=len({k for g in gg for k in g['keys']}),replicate_pairs=len(pp),
                           calibration_formulas=len({g['molecular_formula'] for g in gg if g['split']=='calibration'}),
                           evaluation_formulas=len({g['molecular_formula'] for g in gg if g['split']=='evaluation'})))
    manifest=dict(status='PREPARED_WITHOUT_SPECTRAL_SCORES',utc=datetime.now(timezone.utc).isoformat(),
                  selected_spectra=len(spectra),repeated_raw_rows=len(repeated_rows),cross_identity_collision_rows=collision_rows,
                  unique_replicate_records=len(safe),paired_groups=len(groups),sources=counts,
                  broad_selected_pairs=len(broad),broad_eligible_pairs=len(broad_valid),broad_postclean_exclusions=broad_invalid,
                  broad_raw_collision_pairs=broad_collisions,seconds=time.monotonic()-start,
                  files={name:file_sha(HERE/name) for name in ['PROTOCOL.txt','protocol_freeze.json','prepare.py','spectra_selected.parquet','replicate_groups.json','replicate_positive_pairs.json','broad_pairs.json']},
                  official_train_sha256=file_sha(ROOT/'data/train.parquet'),no_reserved_answers_read=True,no_gpu=True)
    save(HERE/'prepared_manifest.json',manifest);print(json.dumps(manifest,indent=2),flush=True)
if __name__=='__main__':main()
