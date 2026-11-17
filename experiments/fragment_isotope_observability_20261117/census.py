"""Frozen FIT-only spacing census; no chemistry, training or identification."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_n]='1'
import collections as C,hashlib,json,math,sys,threading,time
from pathlib import Path
CPU0=time.process_time();WALL0=time.monotonic()
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
INPUT=ROOT/'experiments/fragment_subgraph_signal_20261117/data/curated_train.jsonl'
INPUT_SHA='4155b772debf09aed83cd552f8e9e9121435d11ddca7fb06b998bb36556d45dd'
CPU_LIMIT=120.;DELTA=1.00335483507;TOL=.002
OFFSETS=(.015,.025,.035,.045,.055,.065,.075,.085,.095,.105)
DELTAS=[DELTA]+[DELTA+s*d for d in OFFSETS for s in (-1,1)]
LABELS=['real']+[f'null_{s:+d}_{d:.3f}' for d in OFFSETS for s in (-1,1)]
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT=512*1024**2
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def save(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)
def guard():
    if time.process_time()-CPU0>=CPU_LIMIT-10:raise TimeoutError('CPU safety margin')
def watchdog(done):
    while not done.wait(.1):
        if time.process_time()-CPU0>=CPU_LIMIT-1:
            save(HERE/'WATCHDOG.json',{'status':'INCOMPLETE','reason':'CPU','pid':os.getpid(),'cpu_seconds':time.process_time()-CPU0})
            os._exit(124)
def pairs(mz,intensity,original,anchors,delta):
    expected=mz[anchors]+delta
    lo=np.searchsorted(mz,expected-TOL,side='left');hi=np.searchsorted(mz,expected+TOL,side='right')
    edges=[]
    for pos in np.flatnonzero(hi>lo):
        i=int(anchors[pos])
        for j in range(int(lo[pos]),int(hi[pos])):
            if intensity[j]>=.001:
                edges.append((abs(float(mz[j]-mz[i]-delta)),float(mz[i]),float(mz[j]),int(original[i]),int(original[j]),i,j))
    occupied=set();chosen=[]
    for edge in sorted(edges):
        _,a,b,_,_,i,j=edge
        if a in occupied or b in occupied:continue
        occupied.update((a,b));chosen.append((i,j))
    m2=0
    for i,j in chosen:
        target=mz[i]+2*delta
        a,b=np.searchsorted(mz,[target-TOL,target+TOL],side='left')
        b=np.searchsorted(mz,target+TOL,side='right')
        m2+=bool(np.any(intensity[int(a):int(b)]>=.001))
    return len(chosen),int(m2)

def view_counts(s):
    guard();assert s['adduct']=='[M+H]+'
    mz=np.asarray(s['mzs'],dtype=np.float64);it=np.asarray(s['intensities'],dtype=np.float64)
    precursor=s.get('precursor_mz');zeros=np.zeros(21,np.int64)
    diagnostic={'source_peaks':len(mz),'retained_peaks':0,'eligible_anchors':0,'integer_mass_peaks':0,'invalid_view':False,
                'duplicate_mass_views':False,'duplicate_mass_entries':0}
    if len(mz)!=len(it) or precursor is None or not math.isfinite(float(precursor)) or float(precursor)<=0:
        diagnostic['invalid_view']=True;return zeros,zeros.copy(),diagnostic
    valid=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)
    if not valid.any():diagnostic['invalid_view']=True;return zeros,zeros.copy(),diagnostic
    maximum=float(it[valid].max());cutoff=float(precursor)-5
    keep=valid&(mz<cutoff);original=np.flatnonzero(keep);mz=mz[keep];it=it[keep]/maximum
    order=np.argsort(mz,kind='stable');mz=mz[order];it=it[order];original=original[order]
    anchors=np.flatnonzero((it>=.01)&(mz+2*max(DELTAS)+TOL<cutoff))
    duplicate_count=len(mz)-len(np.unique(mz))
    diagnostic.update(retained_peaks=len(mz),eligible_anchors=len(anchors),integer_mass_peaks=int(np.sum(mz==np.rint(mz))),
                      duplicate_mass_views=bool(duplicate_count),duplicate_mass_entries=duplicate_count)
    counts=[];m2=[]
    for delta in DELTAS:
        guard();a,b=pairs(mz,it,original,anchors,delta);counts.append(a);m2.append(b)
    return np.asarray(counts),np.asarray(m2),diagnostic

def synthetic_checks():
    s={'adduct':'[M+H]+','precursor_mz':500.,'mzs':[100.,100.+DELTA,200.,200.+DELTA],'intensities':[1.,.1,.7,.07]}
    n,_,d=view_counts(s);assert n[0]==2 and not n[1:].any() and d['eligible_anchors']==4
    s['mzs']=[100.,100.,100.+DELTA,100.+DELTA];s['intensities']=[1.,1.,.1,.1]
    n,_,_=view_counts(s);assert n[0]==1
    s['mzs']=[100.,100.+DELTA,100.+2*DELTA];s['intensities']=[1.,.1,.01]
    n,m2,_=view_counts(s);assert n[0]==1 and m2[0]==1
    assert np.mean([0,1])==.5 and np.mean([.5,0])==.25

def metrics(vectors):
    if not vectors:return None
    rates=np.mean(vectors,axis=0)
    return {'R':rates.tolist(),'maximum_null':float(rates[1:].max()),'identity_count':len(vectors)}
def conditions(m,families):
    if m is None:return {'R_at_least_point1':False,'above_every_null':False,'null_at_most_third':False,'families_at_least_50':False}
    r=m['R'][0];null=m['maximum_null']
    return {'R_at_least_point1':bool(r>=.1),'above_every_null':bool(r>null),'null_at_most_third':bool(null<=r/3),'families_at_least_50':len(families)>=50}

def main():
    controls=limits.resource_limits();DATA.mkdir(exist_ok=True)
    assert not (HERE/'FREEZE.json').exists(),'Preserve the single frozen run'
    done=threading.Event();threading.Thread(target=watchdog,args=(done,),daemon=True).start()
    synthetic_checks();assert sha(INPUT)==INPUT_SHA
    frozen={'input_sha256':INPUT_SHA,'input_bytes':INPUT.stat().st_size,'code_sha256':sha(__file__),
            'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'resource_helper_sha256':sha(limits.__file__),
            'before_values':True,'pid':os.getpid(),'cpu_cap_seconds':CPU_LIMIT,'controls':controls,
            'labels':LABELS,'deltas':DELTAS,'tolerance':TOL,'required_identities':4096,'required_views':4387,
            'development_read':False,'chemistry_calls':0,'synthetic_checks':'PASS'}
    save(HERE/'FREEZE.json',frozen);print(json.dumps({'stage':'frozen','pid':os.getpid(),'cpu_seconds':time.process_time()-CPU0}),flush=True)
    vectors=[];strata=C.defaultdict(list);families=set();tims_families=set();tims_positive=0
    seen=set();total_views=0;quality=C.Counter();total_pairs=np.zeros(21,np.int64);total_m2=total_pairs.copy()
    instrument_views=C.Counter();complete=False;failure=None
    try:
        with INPUT.open('r',encoding='utf-8') as stream,(DATA/'by_identity.jsonl').open('x',encoding='utf-8',newline='\n') as identity_out,(DATA/'by_view.jsonl').open('x',encoding='utf-8',newline='\n') as view_out:
            for line in stream:
                guard();record=json.loads(line)
                identity=record['id'];scaffold=record['scaffold'];spectra=record['spectra'];del record
                assert identity not in seen and spectra;seen.add(identity)
                hits=[];by_instrument=C.defaultdict(list)
                for index,s in enumerate(spectra):
                    n,m2,q=view_counts(s);indicator=(n>=2).astype(float);instrument=str(s.get('instrument_type') or 'UNKNOWN')
                    hits.append(indicator);by_instrument[instrument].append(indicator)
                    total_views+=1;instrument_views[instrument]+=1;total_pairs+=n;total_m2+=m2;quality.update(q)
                    view_out.write(json.dumps({'id':identity,'view':index,'instrument':instrument,'pairs':n.tolist(),'m2_support':m2.tolist(),'quality':q},separators=(',',':'))+'\n')
                values=np.mean(hits,axis=0);vectors.append(values)
                if values[0]>0:families.add(scaffold)
                stratum_values={name:np.mean(rows,axis=0) for name,rows in by_instrument.items()}
                for name,value in stratum_values.items():strata[name].append(value)
                if 'timsTOF' in stratum_values and stratum_values['timsTOF'][0]>0:
                    tims_positive+=1;tims_families.add(scaffold)
                identity_out.write(json.dumps({'id':identity,'scaffold':scaffold,'views':len(hits),'R':values.tolist(),'instruments':{k:v.tolist() for k,v in stratum_values.items()}},separators=(',',':'))+'\n')
                if len(vectors)%512==0:
                    limits.memory();print(json.dumps({'stage':'census','identities':len(vectors),'views':total_views,'cpu_seconds':time.process_time()-CPU0}),flush=True)
        assert len(seen)==4096 and total_views==4387
        complete=True
    except Exception as error:
        failure=type(error).__name__
    guard_elapsed=time.process_time()-CPU0
    aggregate=metrics(vectors);per_instrument={k:metrics(v) for k,v in sorted(strata.items())};tims=per_instrument.get('timsTOF')
    global_conditions=conditions(aggregate,families)
    transfer_conditions={'positive_identities_at_least_50':tims_positive>=50,'families_at_least_20':len(tims_families)>=20,
                         'R_at_least_point1':bool(tims and tims['R'][0]>=.1),
                         'above_every_null':bool(tims and tims['R'][0]>tims['maximum_null']),
                         'null_at_most_third':bool(tims and tims['maximum_null']<=tims['R'][0]/3)}
    gate=complete and all(global_conditions.values()) and all(transfer_conditions.values())
    summary={'status':'COMPLETE' if complete else 'INCOMPLETE','failure_type':failure,
             'decision':('GO_OBSERVABILITY' if gate else 'NO_GO_OBSERVABILITY') if complete else None,
             'transfer_status':'FEASIBLE_COUNTS' if tims is not None else 'INFEASIBLE_TRANSFER',
             'required_identities':4096,'required_views':4387,'processed_identities':len(vectors),'processed_views':total_views,
             'labels':LABELS,'global_metrics':aggregate,'instrument_metrics':per_instrument,'instrument_views':dict(instrument_views),
             'real_support_murcko_groups':len(families),'real_support_tims_identities':tims_positive,'real_support_tims_murcko_groups':len(tims_families),
             'global_gate_conditions':global_conditions,'transfer_gate_conditions':transfer_conditions,
             'pair_counts':total_pairs.tolist(),'m2_descriptive_counts':total_m2.tolist(),'quality':dict(quality),
             'artifact_sha256':{p.name:sha(p) for p in DATA.glob('*.jsonl')},'freeze_sha256':sha(HERE/'FREEZE.json'),
             'pid':os.getpid(),'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,'memory':limits.memory(),'controls':controls,
             'chemistry_calls':0,'development_identities_read':0,'identification_score_computed':False,
             'nulls_are_FDR':False,'isotopes_chemically_identified':False,'natural_isotope_ratios_assumed':False}
    assert sha(__file__)==frozen['code_sha256'] and sha(HERE/'PROTOCOL.txt')==frozen['protocol_sha256']
    assert summary['cpu_seconds']<CPU_LIMIT
    save(HERE/'SUMMARY.json',summary);done.set()
    print(json.dumps({'status':summary['status'],'decision':summary['decision'],'cpu_seconds':summary['cpu_seconds']}),flush=True)

if __name__=='__main__':main()
