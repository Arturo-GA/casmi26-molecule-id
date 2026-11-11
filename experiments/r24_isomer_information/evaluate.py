"""Preregistered, CPU-only isomer/replicate diagnostic; no model fitting."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,sys,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE))
from similarity import NAMES,score_pair,ranking_metrics
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):d.update(b)
    return d.hexdigest()
def h(x):return hashlib.sha256(('R24:'+str(x)).encode()).hexdigest()
def split(formula):return 'calibration' if int(h(formula)[:8],16)%10<3 else 'evaluation'
def ci(values):
    values=np.asarray(values,float);rng=np.random.default_rng(24021)
    if not len(values):return None
    # Chunked bootstrap keeps memory bounded even for 10000 formulas.
    boot=[]
    for _ in range(20):boot.extend(values[rng.integers(0,len(values),(100,len(values)))].mean(1).tolist())
    return dict(mean=float(values.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),formulas=len(values))
def summarize(frame):
    out=[]
    for (source,method),g in frame.groupby(['source','method']):
        stats={name:ci(g.groupby('formula')[name].mean().values) for name in ('paired_auc','top1','mrr25')}
        out.append(dict(source=source,method=method,formulas=g.formula.nunique(),identities=g.key.nunique(),
                        directed_queries=len(g),conditions=g.group_id.nunique(),metrics=stats,
                        chance_top1=float(g.groupby('formula').chance_top1.mean().mean()),
                        query_weighted_auc=float(g.paired_auc.mean()),query_weighted_top1=float(g.top1.mean())))
    return out
def main():
    started=time.monotonic();manifest=read(HERE/'prepared_manifest.json')
    assert not (OUT/'evaluation.json').exists(),'Evaluation already complete; do not overwrite'
    for rel,digest in manifest['files'].items():assert sha(HERE/rel)==digest,rel
    tests=read(OUT/'similarity_checks.json');assert tests['status']=='PASS_ANALYTICAL_FIXTURES'
    assert sha(HERE/'similarity.py')==tests['similarity_sha256']
    save(OUT/'evaluation_intent.json',dict(utc=datetime.now(timezone.utc).isoformat(),code_sha256=sha(Path(__file__)),
         similarity_sha256=sha(HERE/'similarity.py'),prepared_sha256=sha(HERE/'prepared_manifest.json'),
         primary='formula-macro paired AUC, sqrt cosine',no_training=True))
    frame=pd.read_parquet(HERE/'spectra_selected.parquet');spectra={};metadata={}
    for r in frame.itertuples():
        # Include the same fragment peaks plus precursor region, with a common
        # fragment-derived noise floor, so removing precursor does not change noise filtering.
        raw_mz=np.asarray(r.raw_mz,float);raw_it=np.asarray(r.raw_it,float)
        frag=(raw_mz>=10)&(raw_mz<float(r.precursor_mz)-1.5)
        floor=.001*raw_it[frag].max() if frag.any() else 0.
        keep=(raw_mz>=10)&(raw_it>=floor);raw_mz=raw_mz[keep];raw_it=raw_it[keep];raw_it/=raw_it.sum()
        spectra[int(r.row_id)]=(np.asarray(r.mz,float),np.asarray(r.it,float),raw_mz,raw_it,float(r.precursor_mz))
        metadata[int(r.row_id)]=dict(key=r.metric_key,smiles=r.normalized_smiles,formula=r.molecular_formula,
                                   raw_hash=r.raw_hash,source=r.ingest_lib,instrument=r.instrument_type,
                                   adduct=r.adduct,ce=float(r.ce_key),precursor_fraction=r.precursor_fraction)
    del frame
    cache={}
    def score(a,b):
        k=tuple(sorted((int(a),int(b))))
        if k not in cache:
            cache[k]=score_pair(spectra[k[0]],spectra[k[1]])
            assert np.isfinite(cache[k]).all() and (cache[k]>=-1e-12).all() and (cache[k]<=1+1e-12).all()
        return cache[k]
    groups=read(HERE/'replicate_groups.json');positives=read(HERE/'replicate_positive_pairs.json');broad=read(HERE/'broad_pairs.json')
    records=[];positive_records=[]
    def matrix(rows,orientation):
        return np.stack([np.stack([score(q[orientation],r[1-orientation]) for r in rows]) for q in rows])
    def emit(group_id,source,formula,keys,rows,condition,view='single'):
        mats=[]
        for ori in (0,1):
            mat=matrix(rows,ori);mats.append(mat)
            for q,key in enumerate(keys):
                for m,name in enumerate(NAMES):
                    au,t1,rr=ranking_metrics(mat[q,:,m],q)
                    others=np.delete(mat[q,:,m],q)
                    records.append(dict(group_id=group_id,source=source,formula=formula,key=key,orientation=ori,
                        method=name,paired_auc=au,top1=t1,mrr25=rr,chance_top1=1/len(keys),pool_size=len(keys),
                        positive_score=float(mat[q,q,m]),best_negative_score=float(others.max()),view=view,
                        query_row=rows[q][ori],positive_row=rows[q][1-ori],**condition))
        return mats
    for gi,g in enumerate(groups):
        rows=g['rows'];keys=g['keys'];assert len(keys)>=2
        for key,rs in zip(keys,rows):
            a,b=[metadata[r] for r in rs]
            assert a['key']==b['key']==key and a['smiles']==b['smiles'] and a['raw_hash']!=b['raw_hash']
            assert a['formula']==b['formula']==g['molecular_formula']
        emit(g['group_id'],g['ingest_lib'],g['molecular_formula'],keys,rows,
             dict(instrument=g['instrument_type'],adduct=g['adduct'],ce=g['ce_key'],split=g['split']))
        if (gi+1)%300==0:print('GROUPS',gi+1,'/',len(groups),'pairs',len(cache),'seconds',round(time.monotonic()-started,1),flush=True)
    single=pd.DataFrame(records);single.to_parquet(OUT/'single_view_queries.parquet',index=False)
    # Independent records of same-structure variation, for calibration only.
    for p in positives:
        values=score(*p['rows'])
        for method,value in zip(NAMES,values):
            positive_records.append(dict(source=p['ingest_lib'],instrument=p['instrument_type'],adduct=p['adduct'],ce=p['ce_key'],
                 formula=p['molecular_formula'],key=p['key'],method=method,score=float(value),split=split(p['molecular_formula'])))
    pos=pd.DataFrame(positive_records);pos.to_parquet(OUT/'replicate_scores.parquet',index=False)
    thresholds=[]
    for (source,inst,adduct),cal in pos[(pos.method=='sqrt_cosine')&(pos.split=='calibration')].groupby(['source','instrument','adduct']):
        if len(cal)<50 or cal.formula.nunique()<10:continue
        count=cal.groupby('formula').score.transform('size').to_numpy();weights=1/count
        order=np.argsort(cal.score.to_numpy(),kind='stable');scores=cal.score.to_numpy()[order];weights=weights[order]
        threshold=float(scores[np.searchsorted(np.cumsum(weights)/weights.sum(),.05,side='left')])
        accepted=[]
        for g in groups:
            if (g['ingest_lib'],g['instrument_type'],g['adduct'],g['split'])!=(source,inst,adduct,'evaluation'):continue
            for ori in (0,1):
                mat=matrix(g['rows'],ori)[:,:,0]
                for q,key in enumerate(g['keys']):
                    accepted.append(dict(formula=g['molecular_formula'],replicate_accepted=float(mat[q,q]>=threshold),
                                         isomer_accepted=float(np.mean(np.delete(mat[q],q)>=threshold))))
        ev=pd.DataFrame(accepted)
        thresholds.append(dict(source=source,instrument=inst,adduct=adduct,threshold=threshold,calibration_pairs=len(cal),
               calibration_formulas=cal.formula.nunique(),evaluation_queries=len(ev),
               evaluation_replicate_acceptance=ci(ev.groupby('formula').replicate_accepted.mean()) if len(ev) else None,
               evaluation_isomer_acceptance=ci(ev.groupby('formula').isomer_accepted.mean()) if len(ev) else None))
    # Multi-view pools are intersections of metadata-defined panels, never chosen
    # for their measured scores. Enforce identical exact SMILES across all views.
    multi=[];multi_pools=[]
    indexes={}
    for g in groups:
        tag=(g['ingest_lib'],g['instrument_type'],g['molecular_formula'])
        indexes.setdefault(tag,{})[(g['adduct'],float(g['ce_key']))]=g
    specs=[('energies_20_40_60',[('[M+H]+',20.),('[M+H]+',40.),('[M+H]+',60.)],1),
           ('negative_energies_20_40_60',[('[M-H]-',20.),('[M-H]-',40.),('[M-H]-',60.)],1),
           ('adducts_Hpos_Hneg_40',[('[M+H]+',40.),('[M-H]-',40.)],0)]
    for tag,views in indexes.items():
        for experiment,conditions,pivot in specs:
            if not all(c in views for c in conditions):continue
            gs=[views[c] for c in conditions];keys=set.intersection(*[set(g['keys']) for g in gs])
            rowmaps=[dict(zip(g['keys'],g['rows'])) for g in gs]
            keys=sorted([k for k in keys if len({metadata[r]['smiles'] for rm in rowmaps for r in rm[k]})==1],key=h)
            if len(keys)<2:continue
            rows=[[rm[k] for k in keys] for rm in rowmaps]
            gid=h((tag,experiment))[:20]
            multi_pools.append(dict(id=gid,experiment=experiment,source=tag[0],instrument=tag[1],formula=tag[2],keys=keys,rows=rows,conditions=conditions,pivot=pivot))
            for ori in (0,1):
                mm=np.stack([matrix(rs,ori) for rs in rows]);combo=mm.mean(0);base=mm[pivot]
                for qi,key in enumerate(keys):
                    for mi,name in enumerate(NAMES):
                        old=ranking_metrics(base[qi,:,mi],qi);new=ranking_metrics(combo[qi,:,mi],qi)
                        multi.append(dict(group_id=gid,experiment=experiment,source=tag[0],formula=tag[2],key=key,
                            orientation=ori,method=name,pool_size=len(keys),base_auc=old[0],multi_auc=new[0],
                            base_top1=old[1],multi_top1=new[1],base_mrr25=old[2],multi_mrr25=new[2],
                            delta_auc=new[0]-old[0],delta_top1=new[1]-old[1],delta_mrr25=new[2]-old[2],
                            corrected=bool(new[1]==1 and old[1]==0),damaged=bool(new[1]==0 and old[1]==1)))
    mf=pd.DataFrame(multi);mf.to_parquet(OUT/'multiview_queries.parquet',index=False);save(OUT/'multiview_pools.json',multi_pools)
    multi_summary=[]
    if len(mf):
        for (source,exp,method),g in mf.groupby(['source','experiment','method']):
            stats={c:ci(g.groupby('formula')[c].mean()) for c in ('base_auc','multi_auc','delta_auc','base_top1','multi_top1','delta_top1','delta_mrr25')}
            multi_summary.append(dict(source=source,experiment=exp,method=method,formulas=g.formula.nunique(),identities=g.key.nunique(),
                                      directed_queries=len(g),corrected=int(g.corrected.sum()),damaged=int(g.damaged.sum()),metrics=stats,
                                      orientation_deltas={str(k):float(v.groupby('formula').delta_auc.mean().mean()) for k,v in g.groupby('orientation')}))
    # Broad panel: does not have replica ground truth, so reports similarity only.
    broad_records=[]
    for i,p in enumerate(broad):
        values=np.stack([score(a,b) for a,b in zip(p['rows_a'],p['rows_b'])])
        row=dict(formula=p['formula'],key_a=p['key_a'],key_b=p['key_b'],raw_collision=p['raw_collision'])
        for ce,vec in zip((20,40,60),values):
            for name,value in zip(NAMES,vec):row[name+'_'+str(ce)]=float(value)
        row['sqrt_all_ge095']=bool((values[:,0]>=.95).all());row['sqrt_any_ge095']=bool((values[:,0]>=.95).any())
        row['sqrt_mean']=float(values[:,0].mean());row['precursor_fraction_mean']=float(np.mean([metadata[r]['precursor_fraction'] for r in p['rows_a']+p['rows_b']]))
        broad_records.append(row)
        if (i+1)%2000==0:print('BROAD',i+1,'/',len(broad),'pairs',len(cache),'seconds',round(time.monotonic()-started,1),flush=True)
    bf=pd.DataFrame(broad_records);bf.to_parquet(OUT/'broad_pair_scores.parquet',index=False)
    broad_summary=dict(pairs=len(bf),formulas=bf.formula.nunique(),raw_collision_pairs=int(bf.raw_collision.sum()),
       fraction_sqrt_ge095={str(ce):float((bf['sqrt_cosine_'+str(ce)]>=.95).mean()) for ce in (20,40,60)},
       fraction_sqrt_all_ge095=float(bf.sqrt_all_ge095.mean()),fraction_sqrt_any_ge095=float(bf.sqrt_any_ge095.mean()),
       median_sqrt_by_energy={str(ce):float(bf['sqrt_cosine_'+str(ce)].median()) for ce in (20,40,60)},
       fraction_with_precursor_ge095={str(ce):float((bf['with_precursor_cosine_'+str(ce)]>=.95).mean()) for ce in (20,40,60)},
       similarity_not_identification_accuracy=True)
    kk=sorted(cache);np.savez_compressed(OUT/'pair_cache.npz',rows=np.array(kk,dtype=np.int64),scores=np.stack([cache[k] for k in kk]),methods=np.array(NAMES))
    report=dict(status='COMPLETE_PENDING_AUDIT',finished_utc=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-started,
           pair_computations=len(cache),no_models_trained=True,gpu_used=False,competition_submission=False,
           single_view=summarize(single),thresholds=thresholds,multiview=multi_summary,broad=broad_summary,
           primary_scope='Spectral information with measured references, not CASMI prediction or external generalization.',
           files={p.name:sha(p) for p in OUT.glob('*') if p.is_file() and p.name not in ('evaluation.json',)},
           formula_split='fixed30percent calibration70percent evaluation; point summary descriptive over whole panel, threshold evaluated on evaluation only')
    save(OUT/'evaluation.json',report)
    print(json.dumps(dict(status=report['status'],seconds=report['seconds'],pairs=len(cache),broad=broad_summary),indent=2),flush=True)
if __name__=='__main__':main()
