"""Independently reaggregate ISO01 counters; never read original peaks."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import collections as C
import hashlib,json,math,sys,time
from pathlib import Path
CPU0=time.process_time();WALL0=time.monotonic()
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SRC=ROOT/'experiments/fragment_isotope_observability_20261117';DATA=SRC/'data'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT=512*1024**2;CONTROLS=limits.resource_limits()
import numpy as np
CAP=0.
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,v):
    assert not p.exists(),'Preserve auditor artifacts'
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def guard():
    assert time.process_time()-CPU0<CAP,'Audit CPU allowance exhausted'
    return limits.memory()
def rows(p):
    with p.open(encoding='utf-8') as f:
        for line in f:guard();yield json.loads(line)
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=0.,abs_tol=1e-12)
def compare_metrics(vectors,published):
    if not vectors:assert published is None;return None
    values=np.stack(vectors).mean(axis=0)
    assert published['identity_count']==len(vectors) and len(published['R'])==21
    assert np.allclose(values,published['R'],rtol=0,atol=1e-12)
    close(float(values[1:].max()),published['maximum_null']);return values

def main():
    global CAP
    summary=load(SRC/'SUMMARY.json');freeze=load(SRC/'FREEZE.json')
    assert summary['status']=='COMPLETE' and summary['failure_type'] is None
    CAP=min(10.,120-summary['cpu_seconds']-1.);assert CAP>1.
    assert sha(SRC/'FREEZE.json')==summary['freeze_sha256']
    assert sha(SRC/'census.py')==freeze['code_sha256'] and sha(SRC/'PROTOCOL.txt')==freeze['protocol_sha256']
    assert sha(limits.__file__)==freeze['resource_helper_sha256']
    assert freeze['input_sha256']=='4155b772debf09aed83cd552f8e9e9121435d11ddca7fb06b998bb36556d45dd'
    assert freeze['required_identities']==summary['required_identities']==summary['processed_identities']==4096
    assert freeze['required_views']==summary['required_views']==summary['processed_views']==4387
    assert freeze['before_values'] and not freeze['development_read'] and freeze['chemistry_calls']==0
    offsets=(.015,.025,.035,.045,.055,.065,.075,.085,.095,.105)
    labels=['real']+[f'null_{sign:+d}_{d:.3f}' for d in offsets for sign in (-1,1)]
    deltas=[1.00335483507]+[1.00335483507+sign*d for d in offsets for sign in (-1,1)]
    assert freeze['labels']==summary['labels']==labels and freeze['deltas']==deltas and freeze['tolerance']==.002
    assert set(summary['artifact_sha256'])=={'by_identity.jsonl','by_view.jsonl'}
    for name,digest in summary['artifact_sha256'].items():assert sha(DATA/name)==digest
    pins={str(p.relative_to(ROOT)):sha(p) for p in (SRC/'SUMMARY.json',SRC/'FREEZE.json',DATA/'by_identity.jsonl',DATA/'by_view.jsonl')}
    save(HERE/'AUDIT_FREEZE.json',{'before_private_counters':True,'audit_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'input_hashes':pins,'audit_cpu_cap_seconds':CAP})
    byid=C.defaultdict(list);coordinates=set();instrument_views=C.Counter();quality=C.Counter()
    pairtotals=np.zeros(21,np.int64);m2totals=np.zeros(21,np.int64)
    for r in rows(DATA/'by_view.jsonl'):
        coordinate=(r['id'],r['view']);assert coordinate not in coordinates;coordinates.add(coordinate)
        assert type(r['view']) is int and r['view']>=0 and isinstance(r['instrument'],str)
        assert len(r['pairs'])==len(r['m2_support'])==21
        assert all(type(v)is int and v>=0 for v in r['pairs']+r['m2_support'])
        n=np.array(r['pairs'],dtype=np.int64);m2=np.array(r['m2_support'],dtype=np.int64);assert (m2<=n).all()
        q=r['quality'];assert q['source_peaks']>=q['retained_peaks']>=q['eligible_anchors']>=0
        assert 0<=q['integer_mass_peaks']<=q['retained_peaks'] and 0<=q['duplicate_mass_entries']<=q['retained_peaks']
        assert q['duplicate_mass_views']==bool(q['duplicate_mass_entries'])
        assert (2*n<=q['retained_peaks']-q['duplicate_mass_entries']).all()
        if q['invalid_view']:assert not n.any() and not m2.any()
        byid[r['id']].append((r['view'],r['instrument'],(n>=2).astype(float)))
        instrument_views[r['instrument']]+=1;quality.update(q);pairtotals+=n;m2totals+=m2
    assert len(coordinates)==4387 and len(byid)==4096
    records=list(rows(DATA/'by_identity.jsonl'));assert len(records)==4096
    assert len({r['id'] for r in records})==4096 and {r['id'] for r in records}==set(byid)
    vectors=[];strata=C.defaultdict(list);families=set();timsfamilies=set();timspositive=0
    for r in records:
        guard();views=byid[r['id']];assert sorted(v[0] for v in views)==list(range(r['views']))
        assert r['views']==len(views)>0 and isinstance(r['scaffold'],str)
        values=np.stack([v[2] for v in views]).mean(axis=0)
        assert len(r['R'])==21 and np.allclose(values,r['R'],rtol=0,atol=1e-12);vectors.append(values)
        if values[0]>0:families.add(r['scaffold'])
        instruments={v[1] for v in views};assert set(r['instruments'])==instruments
        for instrument in instruments:
            iv=np.stack([v[2] for v in views if v[1]==instrument]).mean(axis=0)
            assert np.allclose(iv,r['instruments'][instrument],rtol=0,atol=1e-12)
            strata[instrument].append(iv)
            if instrument=='timsTOF' and iv[0]>0:timspositive+=1;timsfamilies.add(r['scaffold'])
    rates=compare_metrics(vectors,summary['global_metrics']);assert set(strata)==set(summary['instrument_metrics'])
    irates={name:compare_metrics(v,summary['instrument_metrics'][name]) for name,v in strata.items()}
    assert dict(instrument_views)==summary['instrument_views'] and dict(quality)==summary['quality']
    assert pairtotals.tolist()==summary['pair_counts'] and m2totals.tolist()==summary['m2_descriptive_counts']
    assert len(families)==summary['real_support_murcko_groups']
    assert timspositive==summary['real_support_tims_identities'] and len(timsfamilies)==summary['real_support_tims_murcko_groups']
    null=float(rates[1:].max());global_conditions={'R_at_least_point1':bool(rates[0]>=.1),'above_every_null':bool(rates[0]>null),'null_at_most_third':bool(null<=rates[0]/3),'families_at_least_50':len(families)>=50}
    tims=irates.get('timsTOF');tnull=None if tims is None else float(tims[1:].max())
    transfer={'positive_identities_at_least_50':timspositive>=50,'families_at_least_20':len(timsfamilies)>=20,'R_at_least_point1':bool(tims is not None and tims[0]>=.1),'above_every_null':bool(tims is not None and tims[0]>tnull),'null_at_most_third':bool(tims is not None and tnull<=tims[0]/3)}
    assert global_conditions==summary['global_gate_conditions'] and transfer==summary['transfer_gate_conditions']
    assert summary['transfer_status']==('INFEASIBLE_TRANSFER' if tims is None else 'FEASIBLE_COUNTS')
    decision='GO_OBSERVABILITY' if all(global_conditions.values()) and all(transfer.values()) else 'NO_GO_OBSERVABILITY'
    assert summary['decision']==decision
    assert summary['chemistry_calls']==summary['development_identities_read']==0
    assert not any(summary[k] for k in ('identification_score_computed','nulls_are_FDR','isotopes_chemically_identified','natural_isotope_ratios_assumed'))
    for rel,digest in pins.items():guard();assert sha(ROOT/rel)==digest
    mem=guard();cpu=time.process_time()-CPU0
    out={'status':'PASS_INDEPENDENT_COUNTER_AUDIT','decision':decision,'identities':4096,'views':4387,'arms':21,'duplicate_identity_view_coordinates':0,'R_real':float(rates[0]),'maximum_null':null,'real_support_murcko_groups':len(families),'tims_identity_count':None if tims is None else len(strata['timsTOF']),'tims_R_real':None if tims is None else float(tims[0]),'tims_maximum_null':tnull,'real_support_tims_identities':timspositive,'real_support_tims_murcko_groups':len(timsfamilies),'global_gate_conditions':global_conditions,'transfer_gate_conditions':transfer,'peak_arrays_read':False,'chemistry_calls':0,'development_identities_read':0,'source_spectra_recomputed':False,'census_cpu_seconds':summary['cpu_seconds'],'audit_cpu_seconds':cpu,'combined_with_finalization_reserve_seconds':summary['cpu_seconds']+cpu+1,'cpu_cores':1,'memory':mem,'gpu_used':False,'FDR_claim':False,'identification_claim':False,'freeze_sha256':sha(HERE/'AUDIT_FREEZE.json')}
    save(HERE/'VALIDATION.json',out);print(json.dumps(out,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        print(json.dumps({'status':'AUDIT_STOPPED','error_type':type(e).__name__,'no_identifiers_printed':True}));raise SystemExit(1)
