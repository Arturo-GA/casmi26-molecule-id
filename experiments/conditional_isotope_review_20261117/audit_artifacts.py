"""ISO02 fixed-family artifact audit; no RDKit or original spectra."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import collections as C
import hashlib,json,sys,time
from pathlib import Path
CPU0=time.process_time();HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SRC=ROOT/'experiments/conditional_fragment_isotopes_20261117';DATA=SRC/'data'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT=512*1024**2;CONTROL=limits.resource_limits()
import numpy as np
CAP=0.;ACTIVE=(0,1,2,3,6,7,8);PROTON=1.007276466621
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,v):
    assert not p.exists();p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def guard():
    assert time.process_time()-CPU0<CAP
    return limits.memory()
def rows(p):
    with p.open(encoding='utf-8') as f:
        for line in f:guard();yield json.loads(line)
def hashed(v):return hashlib.sha256(v.encode()).hexdigest()
def main():
    global CAP
    s=load(SRC/'SUMMARY.json');f=load(SRC/'FREEZE.json');pf=load(SRC/'PAIR_FREEZE.json');ivf=load(SRC/'INVENTORY_FREEZE.json')
    assert s['status']=='COMPLETE' and s['error_type'] is None
    CAP=min(20.,600-s['cpu_seconds']-1.);assert CAP>1.
    assert sha(SRC/'FREEZE.json')==s['freeze_sha256'] and sha(SRC/'gate.py')==f['code_sha256'] and sha(SRC/'PROTOCOL.txt')==f['protocol_sha256']
    assert f['source_sha256']=='4155b772debf09aed83cd552f8e9e9121435d11ddca7fb06b998bb36556d45dd'
    assert pf['before_spectral_calculations'] and ivf['before_spectral_calculations'] and ivf['all_one_two_cut_states_completed']
    for name,h in s['private_artifacts'].items():guard();assert sha(DATA/name)==h
    assert sha(DATA/'pairs.json')==pf['pair_roster_sha256'] and sha(DATA/'inventory.json')==ivf['inventory_sha256']
    paths=[SRC/'SUMMARY.json',SRC/'FREEZE.json',SRC/'PAIR_FREEZE.json',SRC/'INVENTORY_FREEZE.json']+[DATA/n for n in s['private_artifacts']]
    pins={str(p.relative_to(ROOT)):sha(p) for p in paths}
    save(HERE/'FREEZE.json',{'before_private_values':True,'audit_sha256':sha(Path(__file__)),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'input_hashes':pins,'audit_cpu_cap_seconds':CAP})
    roster=load(DATA/'pairs.json');pairs=roster['pairs'];parents=roster['parents'];identity_pair={}
    assert len(pairs)==s['fixed_disjoint_pairs']==pf['pairs'] and pairs==sorted(pairs,key=lambda p:(hashed('ISO02-order|'+'|'.join(p)),p))
    for index,pair in enumerate(pairs):
        assert len(pair)==2 and pair==sorted(pair) and pair[0]!=pair[1]
        assert parents[pair[0]]==parents[pair[1]] and len(parents[pair[0]])==9
        for identity in pair:assert identity not in identity_pair;identity_pair[identity]=index
    assert set(parents)==set(identity_pair) and len(parents)==pf['identities']==2*len(pairs)
    masses=np.asarray(f['exact_masses'],float);assert masses.shape==(9,) and (masses>0).all()
    inventories={};formula_count=0
    for r in rows(DATA/'inventory_completed.jsonl'):
        identity=r['id'];assert identity in identity_pair and identity not in inventories
        parent=np.asarray(r['parent'],np.int64);a=np.asarray(r['formulas'],np.int64).reshape(-1,9);c=np.asarray(r['complements'],np.int64).reshape(-1,9)
        m=np.asarray(r['masses'],float);cuts=np.asarray(r['cuts'],np.int64)
        assert np.array_equal(parent,parents[identity]) and a.shape==c.shape and len(a)==len(m)==len(cuts)
        assert (a>=0).all() and (c>=0).all() and np.array_equal(a+c,np.broadcast_to(parent,a.shape))
        assert len({tuple(v) for v in a.tolist()})==len(a)
        assert np.isfinite(m).all() and np.allclose(a@masses+PROTON,m,rtol=0,atol=1e-9) and (np.diff(m)>=0).all()
        assert np.isin(cuts,[1,2]).all() and r['states']==r['expected_states']
        inventories[identity]=(a,m);formula_count+=len(a)
    assert set(inventories)==set(identity_pair)
    assert len(inventories)==s['completed_inventories']==ivf['identities']
    assert formula_count==s['formula_hypotheses']==ivf['formula_hypotheses']
    views=C.defaultdict(list);totals=C.Counter();coordinates=set();useful=set();any_different_ids=set();any_different_pairs=set();held_ids=set()
    for r in rows(DATA/'views.jsonl'):
        q=r['query'];pi=r['pair'];assert q in identity_pair and identity_pair[q]==pi
        coordinate=(q,r['view']);assert coordinate not in coordinates;coordinates.add(coordinate);views[q].append(r['view'])
        a,b=(inventories[k] for k in pairs[pi]);common=r['common']
        assert common==sorted(common,key=lambda e:(hashed('ISO02-envelope|'+float(e['mz']).hex()),e['mz']))
        occupied=set();different=0;held_different=0;held=0
        for index,e in enumerate(common):
            mz=float(e['mz']);sat=float(e['satellite_mz']);assert mz>0 and abs(sat-mz-1.00335483507)<=.002+1e-12
            assert mz not in occupied and sat not in occupied;occupied.update((mz,sat))
            tol=max(.002,10e-6*mz)
            ia=list(range(int(np.searchsorted(a[1],mz-tol,'left')),int(np.searchsorted(a[1],mz+tol,'right'))))
            ib=list(range(int(np.searchsorted(b[1],mz-tol,'left')),int(np.searchsorted(b[1],mz+tol,'right'))))
            assert ia and ib and ia==e['a'] and ib==e['b']
            sa={tuple(map(int,a[0][j,list(ACTIVE)])) for j in ia};sb={tuple(map(int,b[0][j,list(ACTIVE)])) for j in ib}
            delta=sa!=sb and len(sa|sb)>=2;assert delta==e['different_active_compositions']
            role='held' if index%4==3 else 'fit';assert e['role']==role
            different+=delta;held+=role=='held';held_different+=bool(delta and role=='held')
        fit=len(common)-held;usable=fit>=3 and held>=1 and held_different>=1
        assert fit==r['fit_count'] and held==r['held_count'] and held_different==r['held_different'] and usable==r['usable']
        if usable:useful.add(q)
        if different:any_different_ids.add(q);any_different_pairs.add(pi)
        if held_different:held_ids.add(q)
        totals.update(views=1,common_envelopes=len(common),different_composition_envelopes=different,held_different_envelopes=held_different,usable_views=int(usable))
    assert set(views)==set(identity_pair) and len(coordinates)==s['paired_views_examined']
    for indices in views.values():assert sorted(indices)==list(range(len(indices)))
    for k,v in totals.items():assert v==s['envelope_counts'][k]
    assert s['envelope_counts']['detected_envelopes']>=totals['common_envelopes']
    eligibility=load(DATA/'eligibility.json');assert len(eligibility)==len(pairs)
    eligible=0
    for index,r in enumerate(eligibility):
        yes=all(k in useful for k in pairs[index]);assert r=={'pair':index,'identities':pairs[index],'eligible':yes};eligible+=yes
    assert eligible==s['eligible_pairs']==0 and s['eligible_pair_murcko_groups']==0
    assert s['decision']=='INSUFFICIENT_DISTINGUISHING_ISOMER_OPPORTUNITY'
    assert not s['isotope_ratio_scores_computed'] and s['development_queries_read']==0 and not s['certified_fragment_formulas']
    for rel,h in pins.items():guard();assert sha(ROOT/rel)==h
    mem=guard();cpu=time.process_time()-CPU0
    out={'status':'PASS_INDEPENDENT_ARTIFACT_AUDIT','decision':s['decision'],'fixed_disjoint_pairs':len(pairs),'completed_inventories':len(inventories),'formula_hypotheses':formula_count,'paired_views':len(coordinates),'common_envelopes':totals['common_envelopes'],'different_composition_envelopes':totals['different_composition_envelopes'],'held_different_envelopes':totals['held_different_envelopes'],'useful_views':totals['usable_views'],'useful_identities':len(useful),'identities_with_any_different_composition':len(any_different_ids),'pairs_with_any_different_composition':len(any_different_pairs),'eligible_pairs':eligible,'algebraic_balance_and_cached_masses_verified':True,'mass_matches_and_hash_roles_verified':True,'cuts_reenumerated':False,'original_peaks_read':False,'chemistry_calls':0,'development_read':False,'census_cpu_seconds':s['cpu_seconds'],'audit_cpu_seconds':cpu,'combined_with_finalization_reserve_seconds':s['cpu_seconds']+cpu+1,'memory':mem,'gpu_used':False,'fragment_truth_certified':False,'universal_nonidentifiability_claim':False,'freeze_sha256':sha(HERE/'FREEZE.json')}
    save(HERE/'VALIDATION.json',out);print(json.dumps(out,allow_nan=False))
if __name__=='__main__':
    try:main()
    except Exception as e:
        print(json.dumps({'status':'AUDIT_STOPPED','error_type':type(e).__name__,'no_identifiers_printed':True}));raise SystemExit(1)
