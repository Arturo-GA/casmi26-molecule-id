"""Evaluate fixed prototype rules with explicit held-out row separation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,sys,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'r24_isomer_information';OUT=HERE/'results'
sys.path.insert(0,str(HERE));from rules import build,score,accuracy,reproduction
sys.path.insert(0,str(OLD));from similarity import match_scores
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def formula_values(frame,column):
    return frame.groupby(['formula','identity_pair'])[column].mean().groupby('formula').mean()
def summary(values):
    values=np.asarray(values,float);values=values[np.isfinite(values)]
    if not len(values):return None
    rng=np.random.default_rng(25025);boots=values[rng.integers(0,len(values),(2000,len(values)))].mean(1)
    return dict(mean=float(values.mean()),ci95=np.quantile(boots,[.025,.975]).tolist(),ci975=np.quantile(boots,[.0125,.9875]).tolist(),formulas=len(values))
def main():
    start=time.monotonic();manifest=read(HERE/'prepared_manifest.json');checks=read(OUT/'rule_checks.json')
    assert checks['rules_sha256']==sha(HERE/'rules.py')
    for name,digest in manifest['files'].items():assert sha(OLD/'spectra_selected.parquet' if name.startswith('R24_') else HERE/name)==digest
    assert not (OUT/'evaluation.json').exists(),'Do not overwrite completed evaluation'
    save(OUT/'evaluation_freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),evaluate_sha256=sha(Path(__file__)),rules_sha256=sha(HERE/'rules.py'),panels_sha256=sha(HERE/'panels.json')))
    panels=read(HERE/'panels.json');raw=pd.read_parquet(OLD/'spectra_selected.parquet').set_index('row_id')
    want={r for p in panels for r in p['rows_a']+p['rows_b']}
    specs={int(i):(np.asarray(r.mz,float),np.asarray(r.it,float)) for i,r in raw[raw.index.isin(want)].iterrows()}
    predictions=[];signals=[];templates=[];direct_cache={}
    def direct(a,b):
        key=tuple(sorted((a,b)))
        if key not in direct_cache:direct_cache[key]=float(match_scores(*specs[key[0]],*specs[key[1]])[0])
        return direct_cache[key]
    for pi,p in enumerate(panels):
        a=p['rows_a'];b=p['rows_b'];n=len(a)
        for held in range(n):
            ra=[r for i,r in enumerate(a) if i!=held];rb=[r for i,r in enumerate(b) if i!=held]
            qa,qb=a[held],b[held]
            assert not({qa,qb}&set(ra+rb)) and len(set(a+b))==2*n
            assert len({raw.loc[r,'raw_hash'] for r in a+b})==2*n
            t=build([specs[r] for r in ra],[specs[r] for r in rb],p['pair_id']+':'+str(held))
            meta=dict(source=p['ingest_lib'],arm=p['arm'],pair_id=p['pair_id'],formula=p['molecular_formula'],
                      identity_pair='|'.join(sorted([p['key_a'],p['key_b']])),rotation=held,energy=p['ce_key'],adduct=p['adduct'])
            templates.append(dict(**meta,reference_rows_a=ra,reference_rows_b=rb,query_rows=[qa,qb],grid_bins=len(t['centers']),
                 differential_bins=int(t['differential'].sum()),stable_bins=int(t['stable'].sum()) if n==3 else None,
                 random_bins=int(t['random'].sum()),centers_sha256=hashlib.sha256(t['centers'].tobytes()).hexdigest(),
                 mask_sha256=hashlib.sha256(t['differential'].tobytes()+t['stable'].tobytes()+t['random'].tobytes()).hexdigest()))
            for query,truth_a in [(qa,True),(qb,False)]:
                values,coverage=score(t,specs[query])
                values['direct_sqrt']=float(np.mean([direct(query,r) for r in ra])-np.mean([direct(query,r) for r in rb]))
                for method,margin in values.items():
                    predictions.append(dict(**meta,query_row=query,query_key=p['key_a'] if truth_a else p['key_b'],truth_a=truth_a,
                         method=method,margin=margin,accuracy=accuracy(margin,truth_a),coverage=coverage,tie=abs(margin)<=1e-12))
            if n==2:
                for result in reproduction(t,specs[qa],specs[qb]):
                    signals.append(dict(**meta,**result,retention=result['retained']/result['bins'] if result['bins'] else np.nan,
                                        reproducibility=result['reproduced']/result['bins'] if result['bins'] else np.nan))
        if (pi+1)%250==0:print('PANELS',pi+1,'/',len(panels),'seconds',round(time.monotonic()-start,1),flush=True)
    pred=pd.DataFrame(predictions);repro=pd.DataFrame(signals);temp=pd.DataFrame(templates)
    pred.to_parquet(OUT/'predictions.parquet',index=False);repro.to_parquet(OUT/'signal_reproduction.parquet',index=False);temp.to_parquet(OUT/'templates.parquet',index=False)
    metrics=[];contrasts=[];repro_summary=[]
    for (source,arm,method),g in pred.groupby(['source','arm','method']):
        metrics.append(dict(source=source,arm=arm,method=method,score=summary(formula_values(g,'accuracy')),
                            queries=len(g),identities=g.query_key.nunique(),identity_pairs=g.identity_pair.nunique(),tie_fraction=float(g.tie.mean()),
                            query_intensity_coverage=float(g.coverage.mean())))
    for (source,arm),g in pred.groupby(['source','arm']):
        keys=['formula','identity_pair','pair_id','rotation','query_row']
        wide=g.pivot(index=keys,columns='method',values='accuracy').reset_index()
        comparisons=[('differential_vs_l1','l1_differential','l1_all'),('differential_vs_random','l1_differential','random_equal_k'),
                     ('grid_vs_direct','sqrt_cosine','direct_sqrt'),('linear_vs_sqrt','linear_cosine','sqrt_cosine')]
        if arm=='B_held_third_record':comparisons+=[('stable_vs_l1','l1_stable','l1_all'),('stable_vs_random','l1_stable','random_equal_k'),('stable_vs_linear','l1_stable','linear_cosine')]
        for label,a,b in comparisons:
            x=wide.copy();x['delta']=x[a]-x[b];d=formula_values(x,'delta')
            contrasts.append(dict(source=source,arm=arm,contrast=label,delta=summary(d),
                 corrected=int(((x[a]==1)&(x[b]==0)).sum()),damaged=int(((x[a]==0)&(x[b]==1)).sum()),
                 rotation_deltas={str(i):float(formula_values(s,'delta').mean()) for i,s in x.groupby('rotation')}))
    for (source,kind,threshold),g in repro.groupby(['source','kind','threshold']):
        gg=g[g.bins>0]
        repro_summary.append(dict(source=source,kind=kind,threshold=float(threshold),total_templates=len(g),templates_with_markers=len(gg),
                                  total_marker_occurrences=int(gg.bins.sum()),retention=summary(formula_values(gg,'retention')),
                                  reproducibility=summary(formula_values(gg,'reproducibility'))))
    gates=[]
    for source in sorted(set(pred.source)):
        rows=[x for x in contrasts if x['source']==source and x['arm']=='B_held_third_record' and x['contrast'] in ('stable_vs_l1','stable_vs_random')]
        if not rows:status='NO_MATCHED_THIRD_RECORD_PANEL'
        elif any(x['delta']['formulas']<30 for x in rows):status='INSUFFICIENT_FORMULAS'
        elif all(x['delta']['ci975'][0]>0 and all(v>0 for v in x['rotation_deltas'].values()) for x in rows):status='SUPPORTED_ON_MEASURED_REFERENCES_ONLY'
        else:status='NOT_ESTABLISHED'
        gates.append(dict(source=source,stable_rule=status))
    report=dict(status='COMPLETE_PENDING_AUDIT',utc=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-start,
        templates=len(temp),predictions=len(pred),metrics=metrics,contrasts=contrasts,reproduction=repro_summary,scientific_gates=gates,
        measured_references_not_kaggle_model=True,retrospective_R24_development=True,no_reserved_panels_read=True,gpu=False,submission=False,
        files={name:sha(OUT/name) for name in ['predictions.parquet','signal_reproduction.parquet','templates.parquet','evaluation_freeze.json']})
    save(OUT/'evaluation.json',report);print(json.dumps(dict(status=report['status'],seconds=report['seconds'],gates=gates),indent=2))
if __name__=='__main__':main()
