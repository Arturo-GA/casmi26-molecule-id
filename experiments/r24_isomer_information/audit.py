"""Separate reconstruction of metrics and raw-row/assignment checks."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,sys,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'results'
sys.path.insert(0,str(HERE));from similarity import match_scores,NAMES
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):d.update(b)
    return d.hexdigest()
def expected(v,truth):
    x=v[truth];wrong=np.r_[v[:truth],v[truth+1:]]
    au=sum(1. if x>y+1e-12 else .5 if abs(x-y)<=1e-12 else 0. for y in wrong)/len(wrong)
    strict=sum(y>x+1e-12 for y in v);ties=sum(abs(y-x)<=1e-12 for y in v)
    top=float(strict==0)/ties
    rr=sum(1/r if r<=25 else 0. for r in range(strict+1,strict+ties+1))/ties
    return [au,top,rr]
def main():
    start=time.monotonic();manifest=read(HERE/'prepared_manifest.json');evaluation=read(OUT/'evaluation.json')
    for file,digest in manifest['files'].items():assert sha(HERE/file)==digest,file
    for file,digest in evaluation['files'].items():assert sha(OUT/file)==digest,file
    assert read(OUT/'evaluation_intent.json')['code_sha256']==sha(HERE/'evaluate.py')
    groups=read(HERE/'replicate_groups.json');pools=read(OUT/'multiview_pools.json')
    spectra=pd.read_parquet(HERE/'spectra_selected.parquet').set_index('row_id')
    z=np.load(OUT/'pair_cache.npz');lookup={tuple(map(int,k)):v for k,v in zip(z['rows'],z['scores'])}
    def score(a,b):return lookup[tuple(sorted((a,b)))]
    rowcounts=0
    single=pd.read_parquet(OUT/'single_view_queries.parquet').set_index(['group_id','orientation','key','method'])
    for g in groups:
        for ki,(key,rows) in enumerate(zip(g['keys'],g['rows'])):
            aa,bb=spectra.loc[rows[0]],spectra.loc[rows[1]]
            assert aa.raw_hash!=bb.raw_hash and aa.normalized_smiles==bb.normalized_smiles
            assert aa.metric_key==bb.metric_key==key
            assert aa.molecular_formula==bb.molecular_formula==g['molecular_formula']
            for r in (aa,bb):
                assert r.ingest_lib==g['ingest_lib'] and r.instrument_type==g['instrument_type']
                assert r.adduct==g['adduct'] and r.ce_key==g['ce_key'] and abs(r.precursor_error_ppm)<=10
                assert r.ionization_mode==('negative' if r.adduct=='[M-H]-' else 'positive')
            for ori in (0,1):
                matrix=np.stack([score(rows[ori],rr[1-ori]) for rr in g['rows']])
                for mi,method in enumerate(NAMES):
                    got=expected(matrix[:,mi],ki);old=single.loc[(g['group_id'],ori,key,method)]
                    np.testing.assert_allclose(got,old[['paired_auc','top1','mrr25']].to_numpy(float),atol=1e-12)
                    rowcounts+=1
    multi=pd.read_parquet(OUT/'multiview_queries.parquet').set_index(['group_id','orientation','key','method']);multi_checks=0
    for pool in pools:
        for ori in (0,1):
            cube=np.stack([np.stack([np.stack([score(q[ori],r[1-ori]) for r in rows]) for q in rows]) for rows in pool['rows']])
            for qi,key in enumerate(pool['keys']):
                assert len({spectra.loc[r,'normalized_smiles'] for rows in pool['rows'] for r in rows[qi]})==1
                for mi,method in enumerate(NAMES):
                    old=expected(cube[pool['pivot'],qi,:,mi],qi);new=expected(cube.mean(0)[qi,:,mi],qi)
                    row=multi.loc[(pool['id'],ori,key,method)]
                    np.testing.assert_allclose([new[j]-old[j] for j in range(3)],row[['delta_auc','delta_top1','delta_mrr25']].to_numpy(float),atol=1e-12)
                    multi_checks+=1
    # Verify reported macro means from the persisted rows, independently of evaluator aggregation.
    for s in evaluation['single_view']:
        rows=single.reset_index();rows=rows[(rows.source==s['source'])&(rows.method==s['method'])]
        for metric in ('paired_auc','top1','mrr25'):
            values=[float(g[metric].sum()/len(g)) for _,g in rows.groupby('formula')]
            assert abs(sum(values)/len(values)-s['metrics'][metric]['mean'])<1e-12
    # Random raw source rows, selected before looking at values, all fields checked.
    selected=np.random.default_rng(24093).choice(spectra.index.to_numpy(),32,replace=False)
    pf=pq.ParquetFile(ROOT/'data/train.parquet');offset=0;raw_checks=0
    columns=['ingest_lib','normalized_smiles','molecular_formula','adduct','precursor_mz','collision_energy_ev','ms2_mzs','ms2_normalized_intensities']
    for rg in range(pf.num_row_groups):
        n=pf.metadata.row_group(rg).num_rows;wanted=[int(v) for v in selected if offset<=v<offset+n]
        if wanted:
            table=pf.read_row_group(rg,columns=columns,use_threads=False).take(pa.array([v-offset for v in wanted])).to_pylist()
            for rid,raw in zip(wanted,table):
                row=spectra.loc[rid]
                for col in ('ingest_lib','normalized_smiles','molecular_formula','adduct','precursor_mz'):assert raw[col]==row[col]
                assert len(raw['collision_energy_ev'])==1 and round(raw['collision_energy_ev'][0],6)==row.ce_key
                arr={}
                for m,v in zip(raw['ms2_mzs'],raw['ms2_normalized_intensities']):
                    if np.isfinite(m) and np.isfinite(v) and m>0 and v>0:arr[m]=arr.get(m,0.)+v
                mz=np.array(sorted(arr));it=np.array([arr[v] for v in mz]);it/=it.sum()
                np.testing.assert_allclose(mz,row.raw_mz,atol=1e-12);np.testing.assert_allclose(it,row.raw_it,atol=1e-12)
                keep=(mz>=10)&(mz<row.precursor_mz-1.5);m=mz[keep];v=it[keep]
                keep=v>=.001*v.max();m=m[keep];v=v[keep];v/=v.sum()
                np.testing.assert_allclose(m,row.mz,atol=1e-12);np.testing.assert_allclose(v,row.it,atol=1e-12)
                raw_checks+=1
        offset+=n
    # Optimal-assignment audit on real comparisons, incl. difficult same-formula pairs.
    checkkeys=np.random.default_rng(24103).choice(len(z['rows']),200,replace=False);maxgap=0.;maxsym=0.
    for ix in checkkeys:
        a,b=map(int,z['rows'][ix]);aa=spectra.loc[a];bb=spectra.loc[b]
        am=np.asarray(aa.mz);ai=np.asarray(aa.it);bm=np.asarray(bb.mz);bi=np.asarray(bb.it)
        valid=np.abs(am[:,None]-bm[None,:])<=np.maximum(.005,5e-6*np.maximum(am[:,None],bm[None,:]))
        values=np.sqrt(ai[:,None]*bi[None,:])*valid
        r,c=linear_sum_assignment(-values);optimal=float(values[r,c].sum());observed=score(a,b)[0]
        assert optimal+1e-12>=observed
        maxgap=max(maxgap,optimal-observed);maxsym=max(maxsym,float(np.max(np.abs(match_scores(am,ai,bm,bi)-match_scores(bm,bi,am,ai)))))
    assert maxsym<1e-10
    # Calibration formulas must be disjoint from evaluation; explicitly inspect identity overlap.
    rr=pd.read_parquet(OUT/'replicate_scores.parquet');cal=rr[rr.split=='calibration'];ev=rr[rr.split=='evaluation']
    assert not(set(cal.formula)&set(ev.formula))
    identity_overlap=len(set(cal.key)&set(ev.key))
    primary=single.reset_index();primary=primary[(primary.source=='enveda-180')&(primary.method=='sqrt_cosine')]
    positive=rr[(rr.source=='enveda-180')&(rr.method=='sqrt_cosine')]
    report=dict(status='PASS_COMPUTATIONAL_AUDIT',utc=datetime.now(timezone.utc).isoformat(),
      original_file_hashes_checked=len(manifest['files'])+len(evaluation['files']),single_query_method_metrics_recomputed=rowcounts,
      multiview_query_method_metrics_recomputed=multi_checks,raw_source_rows_checked=raw_checks,real_optimal_assignment_comparisons=200,
      largest_optimal_minus_greedy=maxgap,largest_symmetry_error=maxsym,calibration_evaluation_formula_overlap=0,
      calibration_evaluation_identity_overlap=identity_overlap,primary_pool_size_distribution=primary.pool_size.value_counts().sort_index().to_dict(),
      primary_chance_top1=float(primary.groupby('formula').chance_top1.mean().mean()),
      primary_replicate_similarity_quantiles={str(q):float(positive.score.quantile(q)) for q in (.01,.05,.25,.5,.75,.95)},
      primary_replicate_fraction_ge09999=float((positive.score>=.9999).mean()),
      raw_content_duplicate_collapse_only=True,no_acquisition_ids_available=True,
      independent_reviewer=False,method='Separate reconstruction code by the same assistant; not an external review.',
      seconds=time.monotonic()-start)
    (OUT/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
