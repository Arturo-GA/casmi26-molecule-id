import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];R49=HERE.parent/'r49_tims_public_reliability'
sys.path.insert(0,str(R49));from r49_common import read,save,sha,utc,loadz,R47,R46
from audit import independent_metric

def main():
    r=read(HERE/'RESULTS.json');assert not (HERE/'COMPLETED_REVIEW.json').exists()
    for p,h in r['source_pins'].items():assert sha(ROOT/p)==h,p
    a=loadz(R49/'inputs/queries.npz');p=loadz(R49/'predictions/public_scores.npz');c=pd.read_parquet(R49/'inputs/candidates.parquet');roster=pd.read_parquet(R49/'inputs/evaluation_roster.parquet');d=pd.read_parquet(HERE/'per_query_diagnostic.parquet');upper=[];uniform=[];rescues=0;views=0
    for q,row in enumerate(roster.itertuples(index=False)):
        cl,ch=a['candidate_offsets'][q:q+2];vl,vh=a['view_offsets'][q:q+2];sl,sh=p['spectrum_offsets'][q:q+2];raw=p['per_spectrum'][0,sl:sh].reshape(vh-vl,ch-cl).astype(float);keys=c.key.iloc[cl:ch].astype(str).tolist();unique=sorted(set(keys));truth=unique.index(row.key)
        def reduced(x):return np.array([max(value for key,value in zip(keys,x) if key==k) for k in unique])
        u=independent_metric(reduced(raw.mean(0)),truth);s=np.stack([independent_metric(reduced(x),truth) for x in raw]);best=s.max(0);uniform.append(u);upper.append(np.maximum(u,best));rescues+=int(best[1]>u[1]+1e-12);views+=len(raw)
        rec=d[(d.query_index==q)&(d.model=='heldout')].iloc[0];assert abs(rec.uniform_mrr-u[0])<1e-12 and abs(rec.oracle_mrr-best[0])<1e-12
    assert rescues==r['reports']['heldout']['top1_rescuable_queries']
    np.testing.assert_allclose(np.mean(upper,0),[r['reports']['heldout']['oracle_uniform_or_single_view'][k] for k in ('mrr25','top1','top3','recall25')],atol=1e-12)
    old=loadz(R47/'evaluation/metrics.npz');idx=old['names'].tolist().index('uniform');expected=old['metrics'][idx,a['outer_indices'],0];own=d[d.model=='own_r34'].sort_values('query_index').uniform_mrr.to_numpy();np.testing.assert_allclose(own,expected,atol=1e-12,rtol=0)
    f=pd.read_parquet(HERE/'fit_eligible_roster.parquet');A=pd.read_parquet(HERE/'A_eligible_roster.parquet');B=pd.read_parquet(HERE/'B_eligible_roster.parquet')
    for col in ('key','identity_group','scaffold_group'):
        for x,y in ((f,A),(f,B),(f,roster),(A,B),(A,roster),(B,roster)):assert not set(x[col])&set(y[col])
    review=dict(utc=utc(),status='AUDIT_PASSED',primary_view_rankings_recomputed=views,primary_uniform_queries=len(roster),own_uniform_queries_replayed=len(own),fit_A_B_outer_identity_and_scaffold_disjoint=True,oracle_not_predictor=True,result_sha256=sha(HERE/'RESULTS.json'))
    save(HERE/'COMPLETED_REVIEW.json',review);save(HERE/'state.json',dict(utc=utc(),stage='COMPLETE_AUDITED_DIAGNOSTIC',active_process=False,pid=None,scientific_status=r['status']));print(review)

if __name__=='__main__':main()
