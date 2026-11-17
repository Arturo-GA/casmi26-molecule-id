"""Independent FS01 score audit. No producer metrics import or chemistry."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import collections as C
import hashlib,itertools,json,math,sys,time
from pathlib import Path
CPU0=time.process_time();WALL0=time.monotonic()
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SRC=ROOT/'experiments/fragment_subgraph_signal_20261117';DATA=SRC/'data';TRAINER=DATA/'trainer';EVAL=DATA/'evaluation'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT=512*1024**2;CONTROLS=limits.resource_limits()
import numpy as np
ARMS=('FULL','BAG','PERM','FULL_NO_SPECTRUM');TOL=1e-7;CAP=0.
H=np.concatenate(([0.],np.cumsum(1./np.arange(1,26,dtype=float))))

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def readrows(p):
    with p.open(encoding='utf-8') as f:return [json.loads(line) for line in f]
def save(p,v):
    assert not p.exists(),'Preserve independent audit artifacts'
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def guard():
    assert time.process_time()-CPU0<CAP,'Audit CPU budget exhausted'
    return limits.memory()
def metric(position,width):
    if position==0:return dict(mrr25=0.,top1=0.,rank_min=0,rank_max=0)
    end=position+width-1
    rr=0. if position>25 else float((H[min(end,25)]-H[position-1])/width)
    return dict(mrr25=rr,top1=(1./width if position==1 else 0.),rank_min=position,rank_max=end)
def target_metric(keys,ranks,scores,valid,target):
    where=[i for i,k in enumerate(keys) if k==target]
    assert len(where)<=1
    if not where:return metric(0,0)
    targetindex=where[0]
    good=sorted((i for i in range(len(keys)) if valid[i]),key=lambda i:(-float(scores[i]),int(ranks[i]),keys[i]))
    bad=sorted((i for i in range(len(keys)) if not valid[i]),key=lambda i:(int(ranks[i]),keys[i]))
    if not valid[targetindex]:return metric(len(good)+bad.index(targetindex)+1,1)
    start=0
    while start<len(good):
        stop=start+1
        while stop<len(good) and float(scores[good[start]])-float(scores[good[stop]])<=TOL:stop+=1
        if targetindex in good[start:stop]:return metric(start+1,stop-start)
        start=stop
    raise AssertionError('Target lost')
def baseline_metric(keys,ranks,target):
    order=sorted(range(len(keys)),key=lambda i:(int(ranks[i]),keys[i]))
    pos=next((rank for rank,i in enumerate(order,1) if keys[i]==target),0)
    return metric(pos,int(pos!=0))
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=0.,abs_tol=1e-11)
def metric_equal(a,b):
    for k in ('mrr25','top1'):close(a[k],b[k])
    assert a['rank_min']==b['rank_min'] and a['rank_max']==b['rank_max']
def toys():
    # Explicit random-order enumeration is independent of the harmonic calculation.
    for prefix,tied in (([],['truth','b','c']),(['higher'],['truth','b']),([str(i) for i in range(23)],['truth','b','c'])):
        ranks=[(prefix+list(p)).index('truth')+1 for p in itertools.permutations(tied)]
        expected=sum((1./r if r<=25 else 0.) for r in ranks)/len(ranks)
        actual=metric(len(prefix)+1,len(tied));close(actual['mrr25'],expected)
    close(metric(2,2)['mrr25'],5./12)
    assert not math.isclose(metric(2,2)['mrr25'],1./2.5)
    v=target_metric(['a','b','c'],[1,2,3],[0.,-.75e-7,-1.5e-7],[True]*3,'c');assert v['rank_min']==v['rank_max']==3
    v=target_metric(['good','bad'],[2,1],[-100.,0.],[True,False],'good');close(v['top1'],1.)
    v=target_metric(['good','bad'],[2,1],[-100.,0.],[False,False],'bad');close(v['top1'],1.)
    assert target_metric(['a'],[1],[0.],[True],'absent')==metric(0,0)
    return {'explicit_tie_permutation_enumeration':True,'mean_reciprocal_not_reciprocal_mean':True,'rank25_truncation':True,'nontransitive_tolerance':True,'valid_negative_before_invalid':True,'fallback_and_absent_truth':True}
def aggregate(records,arm,ids):
    if not ids:return dict(n=0,mrr25=None,top1_expected=None,top1_rate=None)
    m=[records[q][arm]['mrr25'] for q in ids];t=[records[q][arm]['top1'] for q in ids]
    return dict(n=len(ids),mrr25=float(np.mean(m)),top1_expected=float(sum(t)),top1_rate=float(np.mean(t)))
def contrast(records,families,arm,ids):
    if not ids:return dict(n=0,delta_mrr25=None,net_top1_expected=None,rescue_murcko_groups=0)
    dm=np.array([records[q]['FULL']['mrr25']-records[q][arm]['mrr25'] for q in ids])
    dt=np.array([records[q]['FULL']['top1']-records[q][arm]['top1'] for q in ids])
    return dict(n=len(ids),delta_mrr25=float(dm.mean()),net_top1_expected=float(dt.sum()),top1_gain_identities=int((dt>1e-12).sum()),top1_loss_identities=int((dt < -1e-12).sum()),rescue_murcko_groups=len({families[q] for q,d in zip(ids,dt) if d>1e-12}))
def equal_summary(a,b):
    assert set(a)==set(b)
    for k,v in a.items():
        if v is None:assert b[k] is None
        elif isinstance(v,(int,float)):close(v,b[k])
        else:assert v==b[k]

def main():
    global CAP
    result=load(SRC/'EVALUATION_SUMMARY.json')
    assert result['status']=='COMPLETE_DEVELOPMENT_ONLY' and result['identities']==301
    toy=load(HERE/'METRIC_TOY_CHECK.json');assert toy['audit_sha256']==sha(__file__)
    toy_cpu=float(toy['cpu_seconds'])
    CAP=min(120.-toy_cpu,600-float(result['cpu_seconds'])-toy_cpu-5.);assert CAP>2.
    sf=load(EVAL/'FREEZE.json');ts=load(TRAINER/'SUMMARY.json')
    assert ts['status']=='COMPLETE_THREE_ARMS_SCORES_FROZEN_NO_DEV_LABELS' and set(ts['predictions'])==set(ARMS)
    assert sha(EVAL/'FREEZE.json')==result['freeze_sha256'] and sha(EVAL/'per_identity.jsonl')==result['private_rows_sha256']
    assert sha(TRAINER/'SUMMARY.json')==sf['trainer_summary_sha256'] and ts['predictions']==sf['prediction_hashes']
    assert sf['before_reading_development_truth'] and sf['tie_tolerance']==TOL
    assert sf['gate_delta_mrr25']==.005 and sf['gate_net_top1']==3 and sf['gate_rescue_murcko']==3
    assert sha(SRC/'evaluate.py')==sf['code_sha256']
    assert sha(DATA/'dev_truth.json')==sf['inputs']['dev_truth'] and sha(DATA/'dev_feature_rows.jsonl')==sf['inputs']['dev_feature_rows']
    for relative,digest in sf['frozen_producer_chain'].items():guard();assert sha(SRC/relative)==digest
    for arm in ARMS:guard();assert sha(TRAINER/(arm+'_scores.npz'))==ts['predictions'][arm]
    prefit=load(TRAINER/'PREFIT_GATE.json')
    assert prefit['status']=='PASS_EFFECTIVE_BEFORE_FIT' and sha(TRAINER/'PREFIT_EFFECTIVITY.npz')==prefit['mask_sha256']==sf['prefit_mask_sha256']
    paths=[SRC/'EVALUATION_SUMMARY.json',EVAL/'FREEZE.json',EVAL/'per_identity.jsonl',TRAINER/'SUMMARY.json',TRAINER/'PREFIT_GATE.json',TRAINER/'PREFIT_EFFECTIVITY.npz',DATA/'dev_truth.json',DATA/'dev_feature_rows.jsonl',DATA/'dev_pool.jsonl',DATA/'dev_groups.json']+[TRAINER/(a+'_scores.npz') for a in ARMS]
    frozen={str(p.relative_to(ROOT)):sha(p) for p in paths}
    save(HERE/'METRIC_AUDIT_FREEZE.json',{'after_producer_evaluation_complete':True,'before_audit_metric_values':True,'audit_sha256':sha(__file__),'protocol_sha256':sha(HERE/'METRIC_PROTOCOL.txt'),'input_hashes':frozen,'synthetic_checks':toys(),'audit_cpu_cap_seconds':CAP,'producer_evaluation_cpu_seconds':result['cpu_seconds'],'unmeasured_finalization_reserve_seconds':5})
    truth=load(DATA/'dev_truth.json');groups=load(DATA/'dev_groups.json');rows=readrows(DATA/'dev_feature_rows.jsonl');pool=readrows(DATA/'dev_pool.jsonl')
    assert len(truth)==len(groups)==len(pool)==301 and len({r['key'] for r in truth.values()})==301
    ids=sorted(truth);families={q:(truth[q].get('family') or truth[q].get('scaffold') or 'ACYCLIC') for q in ids}
    published=readrows(EVAL/'per_identity.jsonl');assert len(published)==301
    published={r['query']:r for r in published};assert set(published)==set(ids)==set(groups)
    order={r['row']:r for r in rows};N=len(rows);assert len(order)==N==ts['development_rows']==result['candidate_rows']
    scores={};valid=None
    for arm in ARMS:
        with np.load(TRAINER/(arm+'_scores.npz'),allow_pickle=False) as z:
            s=z['score'];v=z['valid'].astype(bool);rid=z['row_id']
        assert s.shape==v.shape==rid.shape==(N,) and np.isfinite(s).all() and np.array_equal(rid,np.arange(N))
        if valid is not None:assert np.array_equal(valid,v)
        scores[arm]=s;valid=v
    with np.load(TRAINER/'PREFIT_EFFECTIVITY.npz',allow_pickle=False) as z:
        effective=z['effective'].astype(bool);qi=z['query_id'];fi=z['family_id'];rid=z['row_id']
    assert effective.shape==qi.shape==fi.shape==(N,) and np.array_equal(rid,np.arange(N)) and not (effective&~valid).any()
    pools={p['id']:p for p in pool};assert len(pools)==301 and set(pools)==set(ids)
    at=0;record={};effective_ids=[];fallback=[];zero=[];tie_counts=C.Counter();strict_top1=C.Counter()
    for queryindex,q in enumerate(ids):
        guard();candidates=sorted(pools[q]['candidates'],key=lambda c:(c['baseline_rank'],c['key']))
        assert len({c['key'] for c in candidates})==len(candidates)
        indices=np.arange(at,at+len(candidates));keys=[c['key'] for c in candidates];ranks=[c['baseline_rank'] for c in candidates]
        for i,c in zip(indices,candidates):
            r=order[int(i)]
            assert (r['query'],r['candidate_key'],r['baseline_rank'])==(q,c['key'],c['baseline_rank'])
            assert qi[i]==queryindex and fi[i]==groups[q]
            if valid[i]:assert r['valid_views']>0
        if effective[indices].any():effective_ids.append(q)
        if not valid[indices].any():fallback.append(q)
        if all(order[int(i)]['zero_spectral_support'] for i in indices):zero.append(q)
        record[q]={}
        for arm in ARMS:
            m=target_metric(keys,ranks,scores[arm][indices],valid[indices],truth[q]['key']);record[q][arm]=m;metric_equal(m,published[q][arm])
            tie_counts[arm]+=int(m['rank_max']>m['rank_min']>0);strict_top1[arm]+=int(m['rank_min']==m['rank_max']==1)
        record[q]['POOL_BASELINE']=baseline_metric(keys,ranks,truth[q]['key']);metric_equal(record[q]['POOL_BASELINE'],published[q]['POOL_BASELINE'])
        record[q]['V589']=published[q]['V589']
        record[q]['in_pool']=truth[q]['key'] in keys
        assert published[q]['in_pool']==record[q]['in_pool'] and published[q]['family']==families[q]
        assert published[q]['prefit_effective']==(q in effective_ids) and published[q]['fallback_no_valid']==(q in fallback) and published[q]['zero_spectral_support']==(q in zero)
        at+=len(candidates)
    assert at==N
    assert len(effective_ids)==prefit['development']['query_id_effective']==result['effective_identities'] and len(effective_ids)>=50
    assert len({groups[q] for q in effective_ids})>=20
    assert len(fallback)==result['fallback_no_valid_identities'] and len(zero)==result['zero_spectral_support_identities']
    assert sum(record[q]['in_pool'] for q in ids)==result['pool_truth_coverage']
    allarms=ARMS+('POOL_BASELINE','V589')
    calculated={a:aggregate(record,a,ids) for a in allarms}
    for a in allarms:
        equal_summary(calculated[a],result['metrics'][a]);equal_summary(aggregate(record,a,zero),result['zero_spectral_support_metrics'][a])
    contrasts={a:contrast(record,families,a,ids) for a in ('BAG','PERM','FULL_NO_SPECTRUM','POOL_BASELINE','V589')}
    sub={a:contrast(record,families,a,effective_ids) for a in ('BAG','PERM')}
    for a in contrasts:equal_summary(contrasts[a],result['contrasts_full_minus'][a])
    for a in sub:equal_summary(sub[a],result['prefit_effective_contrasts'][a])
    gates={a:dict(mrr=contrasts[a]['delta_mrr25']>=.005-1e-12,top1=contrasts[a]['net_top1_expected']>=3-1e-12,families=contrasts[a]['rescue_murcko_groups']>=3,effective_mrr=sub[a]['delta_mrr25']>0,effective_top1=sub[a]['net_top1_expected']>0) for a in ('BAG','PERM')}
    mechanism=all(all(v.values()) for v in gates.values())
    spectral=contrasts['FULL_NO_SPECTRUM']['delta_mrr25']>0 and contrasts['FULL_NO_SPECTRUM']['net_top1_expected']>0
    assert result['mechanism_gate']==('EXPLORATORY_PASS' if mechanism else 'NO_PASS')
    assert result['spectral_ablation_direction_positive']==spectral and result['candidate_spectral_signal']==(mechanism and spectral)
    for a in ('BAG','PERM'):
        guard();fams=sorted(set(families.values()));totals=[];counts=[]
        for family in fams:
            members=[q for q in ids if families[q]==family];counts.append(len(members));totals.append(sum(record[q]['FULL']['mrr25']-record[q][a]['mrr25'] for q in members))
        draws=np.random.default_rng(20261117).integers(len(fams),size=(1000,len(fams)))
        estimates=np.asarray(totals)[draws].sum(axis=1)/np.asarray(counts)[draws].sum(axis=1)
        observed=result['descriptive_bootstrap'][a]
        assert observed['replicates']==1000 and observed['seed']==20261117 and observed['descriptive_only'] and observed['unit']=='Murcko family'
        assert np.allclose(np.quantile(estimates,[.025,.975]),observed['percentile95_delta_mrr25'],rtol=0,atol=1e-11)
    for rel,digest in frozen.items():guard();assert sha(ROOT/rel)==digest
    mem=guard();cpu=time.process_time()-CPU0
    out={'status':'PASS_INDEPENDENT_METRIC_AUDIT','development_identities':301,'candidate_rows':N,'unique_truth_identities':301,'per_identity_comparisons':301*5,'four_score_hashes_verified':True,'mapping_reconstructed':True,'metrics':{a:calculated[a] for a in ARMS},'contrasts_full_minus_controls':{a:contrasts[a] for a in ('BAG','PERM','FULL_NO_SPECTRUM')},'gate_requirements':gates,'mechanism_gate':result['mechanism_gate'],'candidate_spectral_signal':result['candidate_spectral_signal'],'effective_identities':len(effective_ids),'effective_murcko_groups':len({groups[q] for q in effective_ids}),'fallback_no_valid_identities':len(fallback),'zero_spectral_support_identities':len(zero),'truth_in_tied_block_counts':dict(tie_counts),'strict_top1_counts':dict(strict_top1),'bootstrap_verified':True,'historical_baseline_only_reaggregated':True,'chemistry_calls':0,'model_calls':0,'weights_read':False,'producer_evaluation_cpu_seconds':result['cpu_seconds'],'audit_cpu_seconds':cpu,'toy_cpu_seconds':toy_cpu,'combined_with_finalization_reserve_seconds':result['cpu_seconds']+cpu+toy_cpu+5,'resources':mem,'cpu_cores':1,'gpu_used':False,'natural_novelty_claim':False,'integration_or_leaderboard_claim':False,'Bstar_exposure':'UNKNOWN','freeze_sha256':sha(HERE/'METRIC_AUDIT_FREEZE.json')}
    save(HERE/'METRIC_VALIDATION.json',out);print(json.dumps(out,allow_nan=False))

if __name__=='__main__':
    try:
        if sys.argv[1:]==['--selftest']:
            checks=toys();out={'status':'PASS_SYNTHETIC_ONLY','checks':checks,'audit_sha256':sha(__file__),'cpu_seconds':time.process_time()-CPU0,'real_data_read':False}
            save(HERE/'METRIC_TOY_CHECK.json',out);print(json.dumps(out))
        else:
            assert not sys.argv[1:];main()
    except Exception as e:
        print(json.dumps({'status':'METRIC_AUDIT_STOPPED','error_type':type(e).__name__,'no_identifiers_printed':True}));raise SystemExit(1)
