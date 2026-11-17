"""Independent closed-curation artifact audit; no chemistry/model/source scans."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import collections as C
import hashlib,json,math,re,sys,time
from pathlib import Path
CPU0=time.process_time();WALL0=time.monotonic()
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SRC=ROOT/'experiments/fragment_subgraph_signal_20261117';DATA=SRC/'data';STATE=DATA/'attempt03'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT=512*1024**2;CONTROLS=limits.resource_limits()
import numpy as np
CAP=0.

def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,value):
    assert not p.exists(),'Preserve audit artifact'
    p.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def guard():
    assert time.process_time()-CPU0<CAP,'Audit CPU allowance exhausted'
    return limits.memory()
def rows(p):
    with p.open(encoding='utf-8') as f:
        for line in f:
            guard();yield json.loads(line)
def spectrum_hashes(v):
    assert v['adduct']=='[M+H]+'
    if not v['usable']:
        assert not v['mzs'] and not v['intensities'];return None
    mz=np.asarray(v['mzs'],dtype='<f8');ints=np.asarray(v['intensities'],dtype='<f8')
    assert mz.ndim==ints.ndim==1 and len(mz)==len(ints)>0
    assert np.isfinite(mz).all() and np.isfinite(ints).all() and (mz>0).all() and (ints>=0).all() and ints.sum()>0
    assert v['precursor_mz'] is not None and math.isfinite(v['precursor_mz']) and v['precursor_mz']>0
    order=np.lexsort((ints,mz));pair=np.column_stack((mz[order],ints[order])).astype('<f8')
    exact=hashlib.sha256(pair.tobytes()).hexdigest();pair[:,1]/=pair[:,1].sum()
    return exact,hashlib.sha256(pair.tobytes()).hexdigest()

def main():
    global CAP
    summary=load(SRC/'CURATION_SUMMARY.json');launch=load(STATE/'CURATION_LAUNCH.json')
    assert summary['status']=='COMPLETE' and launch['exit_code']==0 and launch['stop_reason'] is None
    assert summary['prior_cpu_seconds']==launch['prior_cpu_seconds']==570.375
    assert abs(launch['total_cpu_seconds']-(570.375+sum(launch[k] for k in ('worker_cpu_seconds','redirector_cpu_seconds','supervisor_cpu_seconds'))))<.1
    CAP=min(30.,800-launch['total_cpu_seconds']-1.);assert CAP>2.
    manifest=load(DATA/'curation_manifest.json');freeze=load(STATE/'CURATION_FREEZE.json')
    assert sha(DATA/'curation_manifest.json')==summary['curation_manifest_sha256']
    assert sha(STATE/'CURATION_FREEZE.json')==summary['freeze_sha256']==manifest['freeze_sha256']
    assert sha(SRC/'curate.py')==freeze['code_sha256']==launch['code_sha256']
    assert sha(ROOT/'docs/REANUDACION_CIENTIFICA_20261117.txt')==freeze['protocol_sha256']
    assert sha(ROOT/'tools/metric_key.py')==freeze['helper_sha256']
    assert freeze['before_values'] and freeze['no_refill_after_exclusion'] and freeze['truth_not_for_features']
    assert freeze['pins']==manifest['inputs'] and manifest['no_refill']
    assert freeze['prior_cpu_seconds']==570.375 and freeze['cpu_cap_seconds']==800
    assert summary['cpu_cap_seconds']==launch['cpu_cap_seconds']==800
    assert manifest['state_directory'].replace('\\','/')=='data/attempt03'
    previous=load(DATA/'attempt02/CURATION_LAUNCH.json');previous_freeze=load(DATA/'attempt02/CURATION_FREEZE.json')
    assert previous['total_cpu_seconds']==570.375 and previous['exit_code']==1
    assert previous_freeze['pins']==freeze['pins'] and previous_freeze['helper_sha256']==freeze['helper_sha256']
    assert sha(DATA/'attempt02/curate_source.py')==freeze['previous_code_sha256']==previous['code_sha256']
    assert sha(DATA/'attempt02/chemical_cache.jsonl')==freeze['resume_cache_sha256']
    assert sha(SRC/'CURATION_CPU_AMENDMENT_01.txt')==freeze['amendment_sha256']
    assert summary['reused_structure_cache_records']==4398 and summary['reused_pool_cache_records']==25132
    ready,ack=load(STATE/'CURATOR_READY.json'),load(STATE/'CURATOR_ACK.json')
    assert ready['pid']==ack['pid']==launch['worker_pid'] and ready['nonce']==ack['nonce']
    assert launch['nonce_verified'] and (ready['pid']==launch['redirector_pid'] or ready['parent_pid']==launch['redirector_pid'])
    mask=freeze['controls']['cpu_mask'];assert mask>0 and mask&(mask-1)==0
    assert freeze['controls']==summary['controls']==launch['controls']
    assert freeze['controls']['memory_cap_bytes']==3*1024**3 and freeze['controls']['cpu_cores']==1
    for r in freeze['pins'].values():
        assert (ROOT/r['path']).stat().st_size==r['bytes'] and re.fullmatch('[0-9a-f]{64}',r['sha256'])
    assert set(manifest['artifacts'])=={'curated_train.jsonl','dev_queries.jsonl','dev_pool.jsonl','dev_truth.json','dev_groups.json'}
    for name,info in manifest['artifacts'].items():
        guard();assert (DATA/name).stat().st_size==info['bytes'] and sha(DATA/name)==info['sha256']
    cachepaths=[DATA/'attempt02/chemical_cache.jsonl']
    if (STATE/'chemical_cache.jsonl').exists():cachepaths.append(STATE/'chemical_cache.jsonl')
    pinned={str(p.relative_to(ROOT)):sha(p) for p in [SRC/'CURATION_SUMMARY.json',STATE/'CURATION_LAUNCH.json',DATA/'curation_manifest.json',STATE/'CURATION_FREEZE.json',*cachepaths]}
    save(HERE/'CURATION_AUDIT_FREEZE.json',{'before_curated_values':True,'audit_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'inputs':pinned,'cpu_cap_seconds':CAP})
    truth=load(DATA/'dev_truth.json');groups=load(DATA/'dev_groups.json')
    fit=list(rows(DATA/'curated_train.jsonl'));queries=list(rows(DATA/'dev_queries.jsonl'));pool=list(rows(DATA/'dev_pool.jsonl'))
    assert len(truth)==len(groups)==len(queries)==len(pool)==301
    assert set(truth)==set(groups)=={r['id'] for r in queries}=={r['id'] for r in pool}
    assert len(fit)==summary['fit_identities']==manifest['fit_identity_count']
    assert manifest['raw_proposals']==summary['raw_proposals']==4096 and 300<=len(fit)<=4096
    fitkeys={r['key'] for r in fit};truekeys={r['key'] for r in truth.values()}
    assert len(fitkeys)==len(fit) and len(truekeys)==301 and not (fitkeys&truekeys)
    assert all(r['id']==r['key'] for r in fit)
    devscaf={r['scaffold'] for r in truth.values()};fitscaf={r['scaffold'] for r in fit}
    assert not (devscaf&fitscaf) and None not in devscaf|fitscaf
    families=sorted({r['family'] for r in truth.values()})
    assert all(r['family']==(r['scaffold'] or 'ACYCLIC') for r in truth.values())
    assert groups=={q:families.index(r['family']) for q,r in truth.items()}
    assert len(families)==summary['dev_murcko_groups']
    aliases={};cache_seen=C.Counter();knownkeys=fitkeys|truekeys
    for cachepath in cachepaths:
        for r in rows(cachepath):
            key=r.get('key')
            if key in knownkeys:
                cache_seen[key]+=1;aliases.setdefault(key,set()).update(k for k in (key,r.get('raw')) if k)
    assert all(cache_seen[k] for k in knownkeys)
    fa=set().union(*(aliases[k] for k in fitkeys));da=set().union(*(aliases[k] for k in truekeys));assert not (fa&da)
    exactdev=set();normdev=set();devviews=0;invaliddev=0;noH=0
    for r in queries:
        noH+=not r['spectra']
        for v in r['spectra']:
            devviews+=1;h=spectrum_hashes(v)
            if h:exactdev.add(h[0]);normdev.add(h[1])
            else:invaliddev+=1
    fitviews=0;invalidfit=0;spectrumids=set()
    for r in fit:
        valid=0
        for v in r['spectra']:
            fitviews+=1;assert v['spectrum_id'] not in spectrumids;spectrumids.add(v['spectrum_id'])
            h=spectrum_hashes(v)
            if h:valid+=1;assert h[0] not in exactdev and h[1] not in normdev
            else:invalidfit+=1
        assert valid
    assert fitviews==summary['fit_spectra'] and devviews==summary['dev_hplus_views']
    assert invaliddev==summary['dev_unusable_views'] and noH==summary['dev_without_hplus']
    # Producer train_unusable_views is pre identity-level exclusion, so it can exceed retained unusable views.
    assert invalidfit<=summary['train_unusable_views']
    candidates=0;invalid_candidates=0
    for r in pool:
        keys=[x['key'] for x in r['candidates']];ranks=[x['baseline_rank'] for x in r['candidates']]
        assert len(keys)==len(set(keys)) and ranks==sorted(ranks)
        for k in keys:assert re.fullmatch('[A-Z]{14}|INVALID:[0-9a-f]{64}',k)
        invalid_candidates+=sum(k.startswith('INVALID:') for k in keys);candidates+=len(keys)
    assert 0<candidates==summary['dev_pool_output_candidates']<=30743
    assert summary['dev_pool_input_rows']==30743
    assert summary['dev_pool_input_rows']-summary['dev_pool_metric_duplicates']==candidates
    assert invalid_candidates==summary['dev_pool_invalid_keys']
    for rel,digest in pinned.items():guard();assert sha(ROOT/rel)==digest
    for name,info in manifest['artifacts'].items():guard();assert sha(DATA/name)==info['sha256']
    mem=guard();cpu=time.process_time()-CPU0
    out={'status':'PASS_INDEPENDENT_CURATION_ARTIFACT_AUDIT','fit_identities':len(fit),'fit_hplus_views':fitviews,'development_identities':301,'development_hplus_views':devviews,'development_murcko_groups':len(families),'fixed_candidate_rows':candidates,'identity_alias_intersections':0,'murcko_intersections':0,'exact_or_L1_spectral_intersections':0,'duplicate_fit_spectrum_ids':0,'chemistry_calls':0,'original_dataset_rows_read':0,'source_pins_compared_to_producer_freeze':True,'original_source_bytes_rehashed':False,'artifact_hashes_verified':True,'prior_curation_cpu_seconds':launch['total_cpu_seconds'],'audit_cpu_seconds':cpu,'combined_cpu_seconds':launch['total_cpu_seconds']+cpu,'peak_memory':mem,'cpu_cores':1,'gpu_used':False,'blind_evaluation':False,'natural_novelty_claim':False,'Bstar_exposure':'UNKNOWN','freeze_sha256':sha(HERE/'CURATION_AUDIT_FREEZE.json')}
    save(HERE/'CURATION_VALIDATION.json',out);print(json.dumps(out,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        print(json.dumps({'status':'AUDIT_STOPPED','error_type':type(e).__name__,'no_identifiers_printed':True}));raise SystemExit(1)
