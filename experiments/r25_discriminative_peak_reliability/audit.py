"""Independent arithmetic, separation and query-poisoning checks on R25."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,sys,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'r24_isomer_information';OUT=HERE/'results';sys.path.insert(0,str(HERE))
from rules import build,score
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def independent_projection(spec,centers):
    vector=np.zeros(len(centers));unmatched=0.
    for mass,value in zip(*spec):
        index=int(np.argmin(np.abs(centers-mass)))
        if abs(centers[index]-mass)<=max(.005,5e-6*max(centers[index],mass)):vector[index]+=value
        else:unmatched+=value**2
    return vector,unmatched
def hierarchy(g,col):
    per_formula=[]
    for _,fg in g.groupby('formula'):
        pair_means=[float(pg[col].sum()/len(pg)) for _,pg in fg.groupby('identity_pair')]
        per_formula.append(sum(pair_means)/len(pair_means))
    return np.array(per_formula)
def main():
    start=time.monotonic();frozen=read(OUT/'evaluation_freeze.json');ev=read(OUT/'evaluation.json');pins=read(HERE/'prepared_manifest.json')
    assert sha(HERE/'evaluate.py')==frozen['evaluate_sha256'] and sha(HERE/'rules.py')==frozen['rules_sha256']
    for file,digest in ev['files'].items():assert sha(OUT/file)==digest
    for file,digest in pins['files'].items():assert sha(OLD/'spectra_selected.parquet' if file.startswith('R24_') else HERE/file)==digest
    raw=pd.read_parquet(OLD/'spectra_selected.parquet').set_index('row_id')
    spec=lambda i:(np.asarray(raw.loc[i,'mz'],float),np.asarray(raw.loc[i,'it'],float))
    panels={(p['arm'],p['pair_id']):p for p in read(HERE/'panels.json')}
    templates=pd.read_parquet(OUT/'templates.parquet');pred=pd.read_parquet(OUT/'predictions.parquet')
    for t in templates.itertuples():
        ra=list(t.reference_rows_a);rb=list(t.reference_rows_b);qa,qb=map(int,t.query_rows)
        assert not({qa,qb}&set(ra+rb)) and len(set(ra+rb+[qa,qb]))==len(ra)+len(rb)+2
        assert len({raw.loc[r,'raw_hash'] for r in ra+rb+[qa,qb]})==len(ra)+len(rb)+2
        assert len({raw.loc[r,'molecular_formula'] for r in ra+rb+[qa,qb]})==1
        assert len({raw.loc[r,'normalized_smiles'] for r in ra+[qa]})==1
        assert len({raw.loc[r,'normalized_smiles'] for r in rb+[qb]})==1
        assert raw.loc[qa,'metric_key']!=raw.loc[qb,'metric_key']
        assert t.random_bins==(t.stable_bins if t.arm=='B_held_third_record' else t.differential_bins)
    expected=np.where(np.abs(pred.margin)<=1e-12,.5,((pred.margin>0)==pred.truth_a).astype(float))
    np.testing.assert_array_equal(expected,pred.accuracy)
    for m in ev['metrics']:
        g=pred[(pred.source==m['source'])&(pred.arm==m['arm'])&(pred.method==m['method'])]
        values=hierarchy(g,'accuracy');assert abs(values.mean()-m['score']['mean'])<1e-12
        boots=values[np.random.default_rng(25025).integers(0,len(values),(2000,len(values)))].mean(1)
        np.testing.assert_allclose(np.quantile(boots,[.025,.975]),m['score']['ci95'],atol=1e-12)
    checked=0;poisoned=0
    samples=templates.sample(n=min(80,len(templates)),random_state=25096)
    for r in samples.itertuples():
        ra=list(r.reference_rows_a);rb=list(r.reference_rows_b);seed=r.pair_id+':'+str(r.rotation)
        t=build([spec(i) for i in ra],[spec(i) for i in rb],seed)
        assert hashlib.sha256(t['centers'].tobytes()).hexdigest()==r.centers_sha256
        a=np.array([independent_projection(spec(i),t['centers'])[0] for i in ra]);b=np.array([independent_projection(spec(i),t['centers'])[0] for i in rb])
        ma=a.mean(0);mb=b.mean(0);diff=np.abs(ma-mb)>=.01
        stable=diff&((a.min(0)>b.max(0))|(b.min(0)>a.max(0)))
        np.testing.assert_array_equal(diff,t['differential']);np.testing.assert_array_equal(stable,t['stable'])
        for qid in r.query_rows:
            q,uq=independent_projection(spec(qid),t['centers']);d=np.abs(q-mb)-np.abs(q-ma)
            formulas={'l1_all':d.sum(),'l1_differential':d[diff].sum(),'random_equal_k':d[t['random']].sum(),
                      'exclusive_intensity':q[(ma>0)&(mb==0)].sum()-q[(mb>0)&(ma==0)].sum()}
            if len(ra)==2:formulas['l1_stable']=d[stable].sum()
            def co(p,power):
                if power==.5:return np.sqrt(p*q).sum()/np.sqrt(p.sum()*sum(spec(qid)[1]))
                return np.dot(p,q)/(np.sqrt((p*p).sum())*np.sqrt((q*q).sum()+uq))
            formulas['sqrt_cosine']=co(ma,.5)-co(mb,.5);formulas['linear_cosine']=co(ma,1)-co(mb,1)
            got=pred[(pred.arm==r.arm)&(pred.pair_id==r.pair_id)&(pred.rotation==r.rotation)&(pred.query_row==qid)].set_index('method')
            for method,value in formulas.items():assert abs(value-got.loc[method,'margin'])<1e-12;checked+=1
        before={k:v.copy() for k,v in t.items() if isinstance(v,np.ndarray)}
        score(t,(np.array([10000.,20000.]),np.array([.01,.99])))
        for k,v in before.items():np.testing.assert_array_equal(v,t[k])
        swapped=build([spec(i) for i in rb],[spec(i) for i in ra],seed)
        x,_=score(t,spec(r.query_rows[0]));y,_=score(swapped,spec(r.query_rows[0]))
        for k in x:assert abs(x[k]+y[k])<1e-12,k
        poisoned+=1
    # Reproduction metrics from retained counts and independent hierarchy, not trusting ratios.
    sig=pd.read_parquet(OUT/'signal_reproduction.parquet')
    for item in ev['reproduction']:
        g=sig[(sig.source==item['source'])&(sig.kind==item['kind'])&(sig.threshold==item['threshold'])&(sig.bins>0)].copy()
        if not len(g):continue
        for field,numerator in [('retention','retained'),('reproducibility','reproduced')]:
            g['recalc']=g[numerator]/g.bins;assert abs(hierarchy(g,'recalc').mean()-item[field]['mean'])<1e-12
    # R10 pair arithmetic and rank-zero handling, with all absent scores explicitly abstaining.
    pairs=pd.read_parquet(OUT/'r10_near_isomer_pairs.parquet');base=read(OUT/'r10_component_diagnostic.json');component_checks=0
    for item in base['components']:
        method=item['component'];valid=pairs[method+'_available']
        a=pairs[method+'_truth'];b=pairs[method+'_rival']
        values=np.where(~valid,.5,(a>b+1e-12).astype(float)+.5*(np.abs(a-b)<=1e-12))
        np.testing.assert_array_equal(values,pairs[method+'_win']);assert int(valid.sum())==item['available_pairs'];component_checks+=len(pairs)
    out=dict(status='PASS_COMPUTATIONAL_AND_SEPARATION_AUDIT',utc=datetime.now(timezone.utc).isoformat(),
        template_query_separations_checked=len(templates),prediction_metrics_checked=len(pred),sample_margins_independently_recomputed=checked,
        real_query_poisoning_and_candidate_swap_checks=poisoned,r10_component_pair_metrics_checked=component_checks,
        metric_summary_bootstraps_reproduced=len(ev['metrics']),no_query_rows_used_for_reference_weights=True,
        R21_R22_reserved_labels_read=False,independent_external_reviewer=False,seconds=time.monotonic()-start,
        note='Separate arithmetic/check implementation by same assistant; not an independent human or external review.')
    (OUT/'audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
