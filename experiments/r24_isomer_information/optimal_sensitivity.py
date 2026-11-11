"""Audit consequence of greedy-vs-optimal matching, without replacing frozen results."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa
from scipy.optimize import linear_sum_assignment
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE))
from similarity import ranking_metrics
def read(p):return json.loads(p.read_text())
def main():
    start=time.monotonic();spectra=pd.read_parquet(HERE/'spectra_selected.parquet',columns=['row_id','mz','it']).set_index('row_id')
    data={int(i):(np.asarray(r.mz),np.asarray(r.it)) for i,r in spectra.iterrows()}
    cache=np.load(OUT/'pair_cache.npz');exact={};deltas=[];ambiguous=0
    for pair,old in zip(cache['rows'],cache['scores']):
        a,b=map(int,pair);am,ai=data[a];bm,bi=data[b]
        valid=np.abs(am[:,None]-bm[None,:])<=np.maximum(.005,5e-6*np.maximum(am[:,None],bm[None,:]))
        if np.max(valid.sum(0),initial=0)<=1 and np.max(valid.sum(1),initial=0)<=1:
            result=float((np.sqrt(ai[:,None]*bi[None,:])*valid).sum())
        else:
            ambiguous+=1;rr=np.where(valid.any(1))[0];cc=np.where(valid.any(0))[0]
            matrix=np.sqrt(ai[rr,None]*bi[None,cc])*valid[np.ix_(rr,cc)]
            ir,ic=linear_sum_assignment(-matrix);result=float(matrix[ir,ic].sum())
        assert result+1e-12>=old[0];exact[(a,b)]=result;deltas.append(result-old[0])
    def s(a,b):return exact[tuple(sorted((a,b)))]
    rows=[];old=pd.read_parquet(OUT/'single_view_queries.parquet');old=old[old.method=='sqrt_cosine'].set_index(['group_id','orientation','key'])
    for g in read(HERE/'replicate_groups.json'):
        for ori in (0,1):
            for qi,key in enumerate(g['keys']):
                vals=np.array([s(g['rows'][qi][ori],r[1-ori]) for r in g['rows']]);met=ranking_metrics(vals,qi)
                original=old.loc[(g['group_id'],ori,key)]
                rows.append(dict(source=g['ingest_lib'],formula=g['molecular_formula'],auc=met[0],top1=met[1],
                                 delta_auc=met[0]-original.paired_auc,delta_top1=met[1]-original.top1))
    rf=pd.DataFrame(rows);summ=[]
    for source,g in rf.groupby('source'):
        fm=g.groupby('formula')[['auc','top1','delta_auc','delta_top1']].mean().mean()
        summ.append(dict(source=source,**{k:float(v) for k,v in fm.items()},changed_top1_queries=int((g.delta_top1.abs()>1e-12).sum())))
    mr=[]
    for pool in read(OUT/'multiview_pools.json'):
        for ori in (0,1):
            cube=np.array([[[s(q[ori],r[1-ori]) for r in rr] for q in rr] for rr in pool['rows']])
            for qi,key in enumerate(pool['keys']):
                base=ranking_metrics(cube[pool['pivot'],qi],qi);multi=ranking_metrics(cube.mean(0)[qi],qi)
                mr.append(dict(source=pool['source'],experiment=pool['experiment'],formula=pool['formula'],delta_auc=multi[0]-base[0],delta_top1=multi[1]-base[1]))
    mf=pd.DataFrame(mr);multi=[]
    for (source,exp),g in mf.groupby(['source','experiment']):
        means=g.groupby('formula')[['delta_auc','delta_top1']].mean().mean()
        multi.append(dict(source=source,experiment=exp,**{k:float(v) for k,v in means.items()}))
    report=dict(status='PASS_OPTIMAL_MATCHING_SENSITIVITY',comparisons=len(exact),ambiguous_match_graphs=ambiguous,
                changed_scores_above_1e12=int((np.array(deltas)>1e-12).sum()),max_score_increase=float(max(deltas)),
                single_view=summ,multiview=multi,seconds=time.monotonic()-start,
                note='Post-evaluation numerical audit prompted by nonzero assignment gap; original method and selection unchanged.')
    np.savez_compressed(OUT/'optimal_pair_scores.npz',rows=cache['rows'],scores=np.array([exact[tuple(map(int,p))] for p in cache['rows']]))
    (OUT/'optimal_sensitivity.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
