"""Independent arithmetic and separation audit; same agent, not external review."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,math,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'r24_isomer_information';R25=HERE.parent/'r25_discriminative_peak_reliability';OUT=HERE/'results'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):np.testing.assert_allclose(a,b,rtol=2e-10,atol=2e-12)
def grid(specs):
    allmass=sorted(float(m) for mz,it in specs for m in mz);groups=[]
    for m in allmass:
        if not groups or m-groups[-1][0]>max(.005,5e-6*max(m,groups[-1][0])):groups.append([m])
        else:groups[-1].append(m)
    return np.array([sum(g)/len(g) for g in groups])
def project(spec,centers):
    q=np.zeros(len(centers));unmatched_sq=0.;unmatched_mass=0.;unmatched_count=0
    for mass,intensity in zip(*spec):
        distance=np.abs(centers-mass);idx=int(np.argmin(distance))
        if distance[idx]<=max(.005,5e-6*max(float(mass),float(centers[idx]))):q[idx]+=intensity
        else:unmatched_sq+=intensity**2;unmatched_mass+=intensity;unmatched_count+=1
    return q,unmatched_sq,unmatched_mass,unmatched_count
def learned_curve(obs,centers):
    by_identity={}
    for r in obs.itertuples():by_identity.setdefault((r.formula,r.identity,r.bin),[]).append(r.variance)
    by_formula={}
    for (formula,identity,bin),values in by_identity.items():by_formula.setdefault((formula,bin),[]).append(np.mean(values))
    by_bin={}
    for (formula,bin),values in by_formula.items():by_bin.setdefault(bin,[]).append(np.mean(values))
    bins=sorted(by_bin);means=[max(1e-10,float(np.mean(by_bin[b]))) for b in bins]
    return np.exp(np.interp(np.log(centers),np.log(centers[bins]),np.log(means)))
def main():
    start=time.monotonic();result=read(OUT/'evaluation.json');frozen=read(OUT/'run_freeze.json');prepared=read(HERE/'prepared_manifest.json')
    for p,d in frozen['files'].items():assert sha(HERE/p)==d,p
    assert sha(R25/'rules.py')==frozen['r25_rules_sha256'];assert sha(OLD/'spectra_selected.parquet')==prepared['source_sha256']
    for p,d in result['files'].items():assert sha(OUT/p)==d,p
    frame=pd.read_parquet(OLD/'spectra_selected.parquet').set_index('row_id');panels=read(HERE/'panels.json');cal=read(HERE/'calibration.json')
    previous=set()
    for p in read(OLD/'replicate_positive_pairs.json'):previous.update(p['rows'])
    for p in read(OLD/'broad_pairs.json'):previous.update(p['rows_a']+p['rows_b'])
    for p in read(R25/'panels.json'):previous.update(p['rows_a']+p['rows_b'])
    previous_hashes=set(frame.loc[sorted(previous),'raw_hash'])
    queries={p[k] for p in panels for k in ('query_a','query_b')};query_hashes=set(frame.loc[sorted(queries),'raw_hash'])
    assert not queries&previous and not query_hashes&previous_hashes
    formulas={p['molecular_formula'] for p in panels};identities={p[k] for p in panels for k in ('key_a','key_b')}
    cond=['ingest_lib','instrument_type','adduct','ionization_mode','ce_key','molecular_formula']
    for p in panels:
        refs=p['reference_rows_a']+p['reference_rows_b'];assert len(set(refs+[p['query_a'],p['query_b']]))==6
        assert not set(refs)&queries and not set(frame.loc[refs,'raw_hash'])&query_hashes
        for name,key in [('a','key_a'),('b','key_b')]:
            ids=p['reference_rows_'+name]+[p['query_'+name]];rows=frame.loc[ids]
            assert set(rows.metric_key)=={p[key]} and set(rows.normalized_smiles)=={p['smiles_'+name]}
            assert len(set(rows.raw_hash))==3
            for c in cond:assert all(rows[c]==p[c])
    for g in cal:
        assert g['molecular_formula'] not in formulas and g['metric_key'] not in identities
        rows=frame.loc[g['rows']];assert len(set(rows.raw_hash))==2 and not set(rows.raw_hash)&query_hashes
        assert set(rows.metric_key)=={g['metric_key']} and set(rows.normalized_smiles)=={g['normalized_smiles']}
        for c in cond:assert all(rows[c]==g[c])
    fitf={g['molecular_formula'] for g in cal if g['split']=='fit'};valf={g['molecular_formula'] for g in cal if g['split']=='validation'}
    assert not fitf&valf and not (fitf|valf)&formulas
    needed={r for g in cal for r in g['rows']}|queries|{r for p in panels for r in p['reference_rows_a']+p['reference_rows_b']}
    specs={int(i):(np.asarray(r.mz,float),np.asarray(r.it,float)) for i,r in frame[frame.index.isin(needed)].iterrows()}
    obs=pd.read_parquet(OUT/'noise_observations.parquet');model=read(OUT/'noise_model.json');centers=np.array(model['centers']);curves_checked=0
    assert set(model['fitted_formulas'])==fitf
    for key,c in model['curves'].items():
        o=obs[obs.split=='fit'];o=o[o.source==key[7:]] if key.startswith('source:') else o[o.stratum==key[8:]]
        close(learned_curve(o,centers),c['variance']);curves_checked+=1
    # Independently recompute binned noise observations in 60 fixed calibration groups.
    edges=np.array([0,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,.01,.03,.1,.3,1.000001]);observation_checks=0
    for g in cal[::max(1,len(cal)//60)]:
        s=[specs[r] for r in g['rows']];c=grid(s);a=project(s[0],c)[0];b=project(s[1],c)[0];m=(a+b)/2;v=(a-b)**2/2
        bins=np.minimum(np.searchsorted(edges,m,side='right')-1,len(centers)-1)
        for r in obs[obs.group_id==g['group_id']].itertuples():
            mask=bins==r.bin;assert mask.sum()==r.n_peaks;close(m[mask].mean(),r.mean_intensity);close(v[mask].mean(),r.variance);observation_checks+=1
    predictions=pd.read_parquet(OUT/'predictions.parquet');lookup=predictions.set_index(['pair_id','query_row','variant','method']);checks=0
    for p in panels:
        aa=[specs[r] for r in p['reference_rows_a']];bb=[specs[r] for r in p['reference_rows_b']];c=grid(aa+bb)
        a=np.stack([project(s,c)[0] for s in aa]);b=np.stack([project(s,c)[0] for s in bb]);pa_=a.mean(0);pb_=b.mean(0);mean=(pa_+pb_)/2
        key='stratum:'+json.dumps([p[k] for k in ('ingest_lib','instrument_type','adduct','ce_key')],ensure_ascii=False,separators=(',',':'))
        if key not in model['curves']:key='source:'+p['ingest_lib']
        v=np.exp(np.interp(np.log(np.maximum(mean,1e-12)),np.log(centers),np.log(model['curves'][key]['variance'])))
        # With n=2, unbiased sample variance is half the squared reference difference.
        local=((a[0]-a[1])**2+(b[0]-b[1])**2)/4
        def norm(x):return np.maximum(.25,np.minimum(4,x/np.median(x)))
        weights={'intensity_l1':norm(1/np.sqrt(mean+1e-4)), 'global_noise_l1':norm(1/np.sqrt(np.maximum(v,1e-10))),
                 'soft_noise_l1':norm(1/np.sqrt(np.maximum(.75*v+.25*local,1e-10)))}
        rng=np.random.default_rng(int(hashlib.sha256(('R26-weight:'+p['pair_id']).encode()).hexdigest()[:16],16))
        weights['shuffled_weights_l1']=rng.permutation(weights['soft_noise_l1'])
        for row,truth_a in [(p['query_a'],True),(p['query_b'],False)]:
            mz,it=specs[row];rng=np.random.default_rng(int(hashlib.sha256(('R26-query:'+str(row)).encode()).hexdigest()[:16],16))
            for variant,qspec in [('real',(mz,it)),('intensity_permuted',(mz,rng.permutation(it)))]:
                q,unmatched,_,_=project(qspec,c);count,_,_,outside=project((mz,np.ones(len(mz))),c)
                d=np.abs(q-pb_)-np.abs(q-pa_);qnorm=np.sqrt(np.dot(q,q)+unmatched)
                values={'l1_all':float(d.sum()),'sqrt_l1':float((np.abs(np.sqrt(q)-np.sqrt(pb_))-np.abs(np.sqrt(q)-np.sqrt(pa_))).sum()),
                    'linear_cosine':float(np.dot(q,pa_)/(qnorm*np.linalg.norm(pa_))-np.dot(q,pb_)/(qnorm*np.linalg.norm(pb_))),
                    'sqrt_cosine':float(np.sqrt(q*pa_).sum()/np.sqrt(pa_.sum()*sum(qspec[1]))-np.sqrt(q*pb_).sum()/np.sqrt(pb_.sum()*sum(qspec[1]))),
                    'mass_only':float((sum((count>0)&(pa_>0))/math.sqrt(sum(pa_>0))-sum((count>0)&(pb_>0))/math.sqrt(sum(pb_>0)))/math.sqrt(sum(count>0)+outside))}
                for method,w in weights.items():values[method]=sum(float(x*y) for x,y in zip(d,w))
                for method,value in values.items():
                    got=lookup.loc[(p['pair_id'],row,variant,method)];close(value,got.margin);close(q.sum(),got.coverage)
                    acc=.5 if abs(value)<=1e-12 else float((value>0)==truth_a);assert acc==got.accuracy;checks+=1
    assert checks==len(predictions)
    def fv(f,col):return f.groupby(['formula','identity_pair'])[col].mean().groupby('formula').mean()
    def summarize(values):
        arr=np.array(values,float);rng=np.random.default_rng(26026);b=arr[rng.integers(0,len(arr),(5000,len(arr)))].mean(1)
        return float(arr.mean()),np.quantile(b,[.025,.975]),np.quantile(b,[.00625,.99375])
    summaries=0
    for m in result['metrics']:
        f=predictions[(predictions.method==m['method'])&(predictions.variant==m['variant'])];mean,ci95,ci9875=summarize(fv(f,'accuracy'))
        close(mean,m['score']['mean']);close(ci95,m['score']['ci95']);close(ci9875,m['score']['ci9875']);summaries+=1
    wide=predictions[predictions.variant=='real'].pivot(index=['formula','identity_pair','pair_id','query_row'],columns='method',values='accuracy').reset_index()
    for c in result['contrasts']:
        rival=c['contrast'].removeprefix('soft_vs_');f=wide.copy();f['delta']=f.soft_noise_l1-f[rival];mean,ci95,ci9875=summarize(fv(f,'delta'))
        close(mean,c['delta']['mean']);close(ci95,c['delta']['ci95']);close(ci9875,c['delta']['ci9875']);summaries+=1
    masses=predictions[predictions.method=='mass_only'].pivot(index=['pair_id','query_row'],columns='variant',values='margin');close(masses.real,masses.intensity_permuted)
    # Exploratory, explicitly not a replacement for the primary contrasts or decision gate.
    posthoc=[]
    for rival in ['l1_all','sqrt_cosine','soft_noise_l1']:
        f=wide.copy();f['delta']=f.mass_only-f[rival];mean,ci95,ci9875=summarize(fv(f,'delta'))
        posthoc.append(dict(contrast='mass_only_vs_'+rival,mean=mean,ci95=ci95.tolist(),corrected=int(((f.mass_only==1)&(f[rival]==0)).sum()),
                           damaged=int(((f.mass_only==0)&(f[rival]==1)).sum()),status='POSTHOC_DESCRIPTIVE_NOT_SELECTED'))
    (OUT/'exploratory_presence.json').write_text(json.dumps(dict(note='Presence control was predefined, these paired contrasts are posthoc. Not a promotion or full-base improvement.',contrasts=posthoc),indent=2))
    out=dict(status='PASS_SEPARATION_AND_INDEPENDENT_ARITHMETIC',utc=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-start,
        query_records_checked=len(queries),query_contents_absent_from_R24_R25_scores=True,reference_query_conditions_checked=len(panels),
        calibration_groups_checked=len(cal),fit_validation_evaluation_formula_sets_disjoint=True,curves_independently_reconstructed=curves_checked,
        noise_observation_bins_recomputed=observation_checks,prediction_margins_independently_recomputed=checks,summary_bootstraps_reproduced=summaries,
        presence_control_invariant_to_intensity_permutation=True,independent_external_reviewer=False,reserved_R21_R22_labels_read=False)
    (OUT/'audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
