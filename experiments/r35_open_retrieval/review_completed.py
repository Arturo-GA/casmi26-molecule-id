"""Post-run independent metric verification; no changes to frozen R35 artifacts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r35_common import *
import numpy as np,pandas as pd

NAMES=('mrr25','top1','top3','recall25','recall100','recall1000','operational_top1')

def recalculate(ids,scores,target):
    metric=np.zeros(7,float);where=np.flatnonzero(ids==target)
    if not len(where):return metric,0
    assert len(where)==1
    at=int(where[0]);pivot=scores[at]
    # Independent enumeration of hypothetical tie positions, rather than importing evaluate().
    tied_positions=[j+1 for j in range(len(scores)) if abs(scores[j]-pivot)<=1e-6]
    before=sum(float(s)>float(pivot)+1e-6 for s in scores)
    possible=list(range(before+1,before+len(tied_positions)+1))
    count=len(possible);assert count>0
    metric[0]=sum(1/r for r in possible if r<=25)/count
    for i,cutoff in [(1,1),(2,3),(3,25),(4,100),(5,1000)]:metric[i]=sum(r<=cutoff for r in possible)/count
    metric[6]=at==0
    return metric,at+1

def intervals(matrix,groups):
    matrix=np.asarray(matrix,dtype=float)
    if matrix.ndim==1:matrix=matrix[:,None]
    unique,inv=np.unique(groups,return_inverse=True);ng=len(unique)
    totals=np.stack([np.bincount(inv,weights=matrix[:,j],minlength=ng) for j in range(matrix.shape[1])],axis=1)
    sizes=np.bincount(inv,minlength=ng);rng=np.random.default_rng(SEED);draws=[]
    for _ in range(50):
        ix=rng.integers(ng,size=(100,ng))
        weights=np.stack([np.bincount(row,minlength=ng) for row in ix])
        draws.append((weights@totals)/(weights@sizes)[:,None])
    return np.quantile(np.concatenate(draws),[.025,.975],axis=0).T

def main():
    start=time.monotonic();original=read(HERE/'RESULTS.json');st=read(HERE/'state.json')
    assert sha(HERE/'RESULTS.json')==st['results_sha256']
    checks=0
    for name,digest in read(HERE/'RUN_FREEZE.json')['files'].items():assert sha(ROOT/name)==digest;checks+=1
    rm=read(HERE/'ranking/manifest.json');cm=read(HERE/'catalogue/manifest.json')
    for name,digest in rm['files'].items():assert sha(HERE/name)==digest;checks+=1
    for name,digest in cm['files'].items():assert sha(HERE/'catalogue'/name)==digest;checks+=1
    assert rm['utc']<read(HERE/'checks/label_join_started.json')['utc']<original['utc']
    keys=read(HERE/'ranking/identity_keys.json');lookup={k:i for i,k in enumerate(keys)}
    table=pd.read_parquet(HERE/'catalogue/representations.parquet')
    assert len(table)==cm['representations'] and len(set(table.key))==len(keys)==cm['identities']
    assert not table.smiles.duplicated().any()
    catkeys={'union':set(table.key),'coconut':set(table.loc[(table.source&2)!=0,'key'])}
    assert len(catkeys['coconut'])==cm['coconut_identities']
    meta=pd.read_parquet(R32/'data/training_identities.parquet');close=read(R32/'data/development_close_neighbors.json')
    data={};rosters={};queries=0;aggregates=0;calibration_checks=0
    for panel in ('internal','development'):
        roster=meta.iloc[np.load(R34/f'inputs/{panel}_ids.npy')].reset_index(drop=True);rosters[panel]=roster
        targets=np.array([lookup.get(k,-1) for k in roster.key]);n=len(roster)
        poolmaps={}
        for cat in CATALOGS:
            members=roster.key.isin(catkeys[cat]).to_numpy()
            for ppm in PPMS:
                expected=original['panels'][panel][cat][str(ppm)]
                assert int(members.sum())==expected['catalog_coverage']
                for a in ARMS:
                    b=np.load(HERE/f'ranking/{panel}_{cat}_{ppm}_{a}.npz');off=b['offsets'];all_ids=b['ids'];all_scores=b['scores'];b.close();v=[];rr=[];pool=[];signatures=[]
                    for q,target in enumerate(targets):
                        lo,hi=off[q:q+2];ids=all_ids[lo:hi];scores=all_scores[lo:hi]
                        assert len(set(ids))==len(ids) and np.isfinite(scores).all()
                        z,rank=recalculate(ids,scores,target);v.append(z);rr.append(rank);pool.append(len(ids));queries+=1
                        signatures.append(hashlib.sha256(np.sort(ids).tobytes()).hexdigest())
                    if a=='pretrained':poolmaps[cat,ppm]=signatures
                    else:assert signatures==poolmaps[cat,ppm]
                    v=np.asarray(v);rr=np.asarray(rr);pool=np.asarray(pool)
                    saved=np.load(HERE/f'results/{panel}_{cat}_{ppm}_{a}_per_query.npz')
                    assert np.allclose(v,saved['metrics'],rtol=0,atol=1e-13)
                    assert np.array_equal(rr,saved['operational_rank']) and np.array_equal(pool,saved['pool_size'])
                    d=expected['arms'][a];present=rr>0
                    assert int(present.sum())==d['in_window'] and int((~members).sum())==d['catalog_absent']
                    assert int((members&~present).sum())==d['catalog_present_outside_window']
                    assert int((rr>25).sum())==d['in_window_beyond25']
                    masks={'unconditional':np.ones(n,bool),'conditional_window':present}
                    for label,mask in masks.items():
                        assert d[label]['n']==int(mask.sum())
                        for j,name in enumerate(NAMES):
                            value=float(v[mask,j].mean()) if mask.any() else None
                            assert (value is None and d[label][name] is None) or abs(value-d[label][name])<1e-12
                            aggregates+=1
                    if panel=='development':
                        masks={'rare':roster.rare.to_numpy(bool),'common':~roster.rare.to_numpy(bool),
                            'close':np.array([bool(close.get(str(int(i)),[])) for i in roster.molecule_index]),
                            'catalog_present':members,'multi_candidate':pool>=2,'pool_2_25':(pool>=2)&(pool<=25),
                            'pool_26_100':(pool>25)&(pool<=100),'pool_over100':pool>100}
                        for src in ['enveda-180','gnps','riken','mona','massbank']:
                            masks['source_membership_'+src]=roster.libs.astype(str).str.contains(src,regex=False).to_numpy()
                        for label,mask in masks.items():
                            expected_stratum=d['strata'][label];assert expected_stratum['n']==int(mask.sum())
                            for j,name in enumerate(NAMES):
                                value=float(v[mask,j].mean()) if mask.any() else None
                                assert (value is None and expected_stratum[name] is None) or abs(value-expected_stratum[name])<1e-12
                                aggregates+=1
                    data[panel,cat,ppm,a]=(v,rr,pool)
                log('METRIC_AUDIT_PROGRESS',panel=panel,catalog=cat,ppm=ppm)
    cis=0;roster=rosters['development'];groups=roster.scaffold_group.to_numpy()
    for cat in CATALOGS:
        expected=original['panels']['development'][cat]['20']['pretrained_paired_deltas'];deltas=[];indexes=[]
        p=data['development',cat,20,'pretrained'][0]
        for rival in ('scratch','acquisition','frequency_prior','mass_only'):
            alt=data['development',cat,20,rival][0]
            for index,name in [(0,'mrr25'),(1,'top1'),(3,'recall25')]:
                deltas.append(p[:,index]-alt[:,index]);indexes.append((rival,name))
        matrix=np.column_stack(deltas);bounds=intervals(matrix,groups)
        for j,(rival,name) in enumerate(indexes):
            assert abs(matrix[:,j].mean()-expected[rival][name]['delta'])<1e-12
            assert np.allclose(bounds[j],expected[rival][name]['ci95'],atol=1e-12,rtol=0);cis+=1
    perm=np.load(PROBE/'inputs/development_permutation.npy');swappable=perm!=np.arange(4096)
    targets=np.array([lookup[k] for k in roster.key])
    for a in ARMS[:3]:
        b=np.load(HERE/f'ranking/development_union_20_{a}_swapped.npz');off=b['offsets'];all_ids=b['ids'];all_scores=b['scores'];b.close();values=[]
        for q,t in enumerate(targets):
            lo,hi=off[q:q+2];value,_=recalculate(all_ids[lo:hi],all_scores[lo:hi],t);values.append(value);queries+=1
        values=np.asarray(values);saved=np.load(HERE/f'results/development_union_20_{a}_swapped_per_query.npz')
        assert np.allclose(values,saved['metrics'],atol=1e-13,rtol=0)
        delta=data['development','union',20,a][0][swappable,0]-values[swappable,0]
        bounds=intervals(delta,groups[swappable])[0];expected=original['swapped_controls'][a]
        assert np.allclose(bounds,expected['ci95'],atol=1e-12,rtol=0);cis+=1
    for cat in CATALOGS:
        for a in ARMS:
            cal=original['calibrators'][cat][a]
            if cal['status'].startswith('NOT_FIT'):continue
            b=np.load(HERE/f'ranking/development_{cat}_20_{a}.npz')
            x=(b['confidence']-np.array(cal['scale_mean']))/np.array(cal['scale_std'])
            logit=x@np.array(cal['coefficients'])[0]+cal['intercept'][0]
            probability=np.exp(-np.logaddexp(0,-logit));v,rr,pool=data['development',cat,20,a];probability[pool==0]=0
            recorded=np.load(HERE/f'results/calibration_{cat}_{a}.npy')
            assert np.allclose(probability,recorded,atol=1e-14,rtol=0)
            y=v[:,6];assert abs(np.mean((probability-y)**2)-cal['brier'])<1e-12
            ece=0.;bin_ids=np.minimum((probability*10).astype(int),9)
            for k in range(10):
                mask=bin_ids==k
                if mask.any():ece+=abs(probability[mask].sum()-y[mask].sum())/len(y)
            assert abs(ece-cal['ece10'])<1e-12
            for t in (.5,.7,.9):
                mask=probability>=t;rec=cal['thresholds'][str(t)];assert int(mask.sum())==rec['n']
                if mask.any():assert abs(y[mask].mean()-rec['accuracy'])<1e-12
            calibration_checks+=1
    rare=roster.rare.to_numpy(bool);extra={}
    for label,mask in [('rare',rare),('close',np.array([bool(close.get(str(int(i)),[])) for i in roster.molecule_index]))]:
        extra[label]={}
        for rival in ('scratch','acquisition'):
            diff=data['development','union',20,'pretrained'][0][mask,0]-data['development','union',20,rival][0][mask,0]
            extra[label][rival]=dict(n=int(mask.sum()),delta_mrr25=float(diff.mean()),ci95=intervals(diff,groups[mask])[0].tolist())
    result=dict(status='PASS',utc=utc(),seconds=time.monotonic()-start,pins_verified=checks,query_rankings_verified=queries,
        aggregations_verified=aggregates,cluster_intervals_verified=cis,calibrators_verified=calibration_checks,
        files_reused_without_new_inference=True,external_reviewer=False,own_independent_calculation=True,
        raw_results_sha256=sha(HERE/'RESULTS.json'),posthoc_stratum_intervals=extra,
        catalog_coverage_is_not_evidence_of_generalization=True,confirmation_access=False)
    save(HERE/'checks/completed_metrics_audit.json',result);log('COMPLETED_METRIC_AUDIT_PASS',queries=queries,seconds=result['seconds'])

if __name__=='__main__':main()
