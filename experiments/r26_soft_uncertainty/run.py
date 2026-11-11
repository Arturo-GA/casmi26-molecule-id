"""One frozen R26 calibration/evaluation; never selects hyperparameters."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,sys,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OLD=HERE.parent/'r24_isomer_information';OUT=HERE/'results'
sys.path.insert(0,str(HERE));from noise import observation,fit,template,score,accuracy,permute_query,variance
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def formula_values(f,col):return f.groupby(['formula','identity_pair'])[col].mean().groupby('formula').mean()
def summary(values):
    a=np.asarray(values,float);assert np.isfinite(a).all() and len(a)
    rng=np.random.default_rng(26026);b=a[rng.integers(0,len(a),(5000,len(a)))].mean(1)
    return dict(mean=float(a.mean()),ci95=np.quantile(b,[.025,.975]).tolist(),ci9875=np.quantile(b,[.00625,.99375]).tolist(),formulas=len(a))
def half(formula):return int(hashlib.sha256(('R26-half:'+formula).encode()).hexdigest()[:8],16)%2
def main():
    start=time.monotonic();assert not (OUT/'evaluation.json').exists(),'Completed output cannot be replaced'
    manifest=read(HERE/'prepared_manifest.json');contracts=read(OUT/'contracts.json')
    for file,digest in manifest['files'].items():assert sha(HERE/file)==digest,file
    assert sha(OLD/'spectra_selected.parquet')==manifest['source_sha256']
    assert contracts['noise_sha256']==sha(HERE/'noise.py')
    save(OUT/'run_freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),files={n:sha(HERE/n) for n in ['run.py','noise.py','PROTOCOL.txt','panels.json','calibration.json']},
        r25_rules_sha256=sha(HERE.parent/'r25_discriminative_peak_reliability/rules.py'),query_scores_computed=False))
    panels=read(HERE/'panels.json');cal=read(HERE/'calibration.json')
    needed={r for g in cal for r in g['rows']}|{r for p in panels for r in p['reference_rows_a']+p['reference_rows_b']+[p['query_a'],p['query_b']]}
    frame=pd.read_parquet(OLD/'spectra_selected.parquet',columns=['row_id','mz','it']).set_index('row_id')
    specs={int(i):(np.asarray(r.mz,float),np.asarray(r.it,float)) for i,r in frame[frame.index.isin(needed)].iterrows()};del frame
    observations=[]
    for i,g in enumerate(cal):
        observations.extend(observation(specs[g['rows'][0]],specs[g['rows'][1]],g))
        if (i+1)%500==0:print('CALIBRATION',i+1,'/',len(cal),'seconds',round(time.monotonic()-start,1),flush=True)
    obs=pd.DataFrame(observations);obs.to_parquet(OUT/'noise_observations.parquet',index=False)
    model=fit(obs);save(OUT/'noise_model.json',model)
    model_hash=sha(OUT/'noise_model.json')
    validation=[]
    meta_by_group={g['group_id']:g for g in cal}
    for r in obs[obs.split=='validation'].itertuples():
        v,key=variance(model,meta_by_group[r.group_id],np.array([r.mean_intensity]))
        validation.append(dict(group_id=r.group_id,formula=r.formula,identity=r.identity,bin=r.bin,observed=r.variance,predicted=float(v[0]),curve_key=key))
    val=pd.DataFrame(validation);val.to_parquet(OUT/'noise_validation.parquet',index=False)
    by_formula=val.groupby(['formula','identity'])[['observed','predicted']].mean().groupby('formula').mean()
    fit_report=dict(fit_formulas=len(model['fitted_formulas']),fit_identities=len(model['fitted_identities']),curves=len(model['curves']),
        validation_formulas=len(by_formula),mean_observed_variance=float(by_formula.observed.mean()),mean_predicted_variance=float(by_formula.predicted.mean()),
        formula_median_predicted_observed_ratio=float(np.median(by_formula.predicted/np.maximum(by_formula.observed,1e-10))),
        hyperparameters_selected_on_validation=False)
    save(OUT/'calibration_diagnostic.json',fit_report)
    print('NOISE_CURVES',len(model['curves']),'frozen before queries',flush=True)
    predictions=[];templates=[]
    for p in panels:
        t=template([specs[r] for r in p['reference_rows_a']],[specs[r] for r in p['reference_rows_b']],model,p)
        base=dict(pair_id=p['pair_id'],source=p['ingest_lib'],formula=p['molecular_formula'],identity_pair='|'.join(sorted([p['key_a'],p['key_b']])),
                  energy=p['ce_key'],adduct=p['adduct'])
        templates.append(dict(**base,curve_key=t['noise_curve_key'],grid_bins=len(t['centers']),
            centers_sha256=hashlib.sha256(t['centers'].tobytes()).hexdigest(),weights_sha256=hashlib.sha256(t['weights']['soft_noise_l1'].tobytes()).hexdigest(),
            weight_min=float(t['weights']['soft_noise_l1'].min()),weight_max=float(t['weights']['soft_noise_l1'].max()),
            clipped_low_fraction=float((t['weights']['soft_noise_l1']==.25).mean()),clipped_high_fraction=float((t['weights']['soft_noise_l1']==4).mean())))
        for row,truth_a,key in [(p['query_a'],True,p['key_a']),(p['query_b'],False,p['key_b'])]:
            for variant,q in [('real',specs[row]),('intensity_permuted',permute_query(specs[row],row))]:
                values,coverage=score(t,q)
                for method,margin in values.items():
                    predictions.append(dict(**base,query_row=row,query_key=key,truth_a=truth_a,variant=variant,method=method,margin=margin,
                        accuracy=accuracy(margin,truth_a),tie=abs(margin)<=1e-12,coverage=coverage))
    pred=pd.DataFrame(predictions);pred.to_parquet(OUT/'predictions.parquet',index=False);pd.DataFrame(templates).to_parquet(OUT/'templates.parquet',index=False)
    assert sha(OUT/'noise_model.json')==model_hash
    metrics=[]
    for (variant,method),g in pred.groupby(['variant','method']):
        metrics.append(dict(variant=variant,method=method,score=summary(formula_values(g,'accuracy')),decisions=len(g),identities=g.query_key.nunique(),
                            tie_fraction=float(g.tie.mean()),intensity_coverage=float(g.coverage.mean())))
    contrasts=[]
    keys=['formula','identity_pair','pair_id','query_row'];wide=pred[pred.variant=='real'].pivot(index=keys,columns='method',values='accuracy').reset_index()
    primary=['l1_all','sqrt_l1','intensity_l1','sqrt_cosine']
    for rival in primary+['linear_cosine','global_noise_l1','shuffled_weights_l1','mass_only']:
        x=wide.copy();x['delta']=x.soft_noise_l1-x[rival];x['half']=x.formula.map(half)
        contrasts.append(dict(contrast='soft_vs_'+rival,primary=rival in primary,delta=summary(formula_values(x,'delta')),
             corrected=int(((x.soft_noise_l1==1)&(x[rival]==0)).sum()),damaged=int(((x.soft_noise_l1==0)&(x[rival]==1)).sum()),
             halves={str(k):dict(delta=float(formula_values(g,'delta').mean()),formulas=g.formula.nunique()) for k,g in x.groupby('half')}))
    primary_results=[x for x in contrasts if x['primary']]
    if wide.formula.nunique()<30:gate='INSUFFICIENT_FORMULAS'
    elif all(x['delta']['ci9875'][0]>0 and all(y['delta']>0 for y in x['halves'].values()) for x in primary_results):gate='SUPPORTED_ON_MEASURED_REFERENCES_ONLY'
    else:gate='NOT_ESTABLISHED'
    result=dict(status='COMPLETE_PENDING_AUDIT',utc=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-start,
        panel=manifest['summary'],calibration=fit_report,metrics=metrics,contrasts=contrasts,scientific_gate=gate,
        distinction='New records relative to R24/R25; known identities and measured reference candidates. Not full model or Kaggle performance.',
        no_reserved_panels_read=True,gpu=False,submission=False,noise_model_sha256=model_hash,
        files={n:sha(OUT/n) for n in ['predictions.parquet','templates.parquet','noise_observations.parquet','noise_validation.parquet','noise_model.json','run_freeze.json']})
    save(OUT/'evaluation.json',result)
    save(HERE/'state.json',dict(status=result['status'],utc=result['utc'],scientific_gate=gate,cpu_threads=1,gpu=False,R21_R22='PAUSED'))
    print(json.dumps(dict(status=result['status'],seconds=result['seconds'],gate=gate,metrics=[dict(method=m['method'],mean=m['score']['mean']) for m in metrics if m['variant']=='real']),indent=2),flush=True)
if __name__=='__main__':main()
