"""FS01 restricted data curation; no historical model import, fit or scoring."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','ARROW_NUM_THREADS'):os.environ[name]='1'
import argparse,collections as C,ctypes,hashlib,json,math,re,signal,subprocess,sys,time,uuid
from ctypes import wintypes as W
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
STATE=DATA/'attempt03';PRIOR_CPU=570.375;CPU_CAP=800
RESUME_CACHE=DATA/'attempt02/chemical_cache.jsonl'
RESUME_CACHE_SHA='d4809544c41702333827afe085c9f9d1332ea75f9d30d8d9efc987ac4315ba76'
PREVIOUS_CODE_SHA='66f572f480e6131e1b33504d4200cb3c3225f32048a9891d9859c121aea4919d'
AMENDMENT=HERE/'CURATION_CPU_AMENDMENT_01.txt'
CPU0=time.process_time();WALL0=time.monotonic();JOB=None;STOP=False
TAG='20261117-FSG01';HPLUS='[M+H]+'
SOURCES={'train':ROOT/'data/train.parquet','roster':ROOT/'.cache/r85_selective/net_plan.npz',
 'queries':ROOT/'.cache/r90_transfer/dev_queries.parquet','pool':ROOT/'.cache/r90_transfer/dev_pool.parquet',
 'truth_csv':ROOT/'experiments/r90_r91_v589_transfer/results/dev_por_consulta.csv',
 'catalog_csv':ROOT/'experiments/r81_r82_parallel/catalog_by_query.csv',
 'query_rows':ROOT/'.cache/r80_polarity/query_rows.json'}
EXPECTED={'train':'9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98',
 'roster':'44e6b236d404f6a3bffe4d73a95b5cd06daf8522fe772bb45748cdcac9269942',
 'queries':'96cbb71ff738ad25b69dd9b03d735440ed641eb7413d4d40bf427fa9d87fabd4',
 'pool':'eb45a5cb3e7af49a67c8415a70f163c08e909ad8541e55845eed9b5c76656a96',
 'query_rows':'18cfc48b3f980951b87d82fff5e7c70395b5b692afa43c585861e91916f6a9c0'}
HELPER_SHA='1e0382afba554c23d35771205ae1c35976617ceee32c9d2ab639e3013d883681'
PROTOCOL=ROOT/'docs/REANUDACION_CIENTIFICA_20261117.txt'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def hash_text(s):return hashlib.sha256(s.encode('utf-8')).hexdigest()
def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,value):
    p=Path(path);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8');os.replace(tmp,p)
def jsonl(path,rows):
    with Path(path).open('x',encoding='utf-8',newline='\n') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
def guard():
    assert not STOP and not (STATE/'CURATION_PAUSE_REQUEST.json').exists(),'Curation paused'
    assert PRIOR_CPU+time.process_time()-CPU0<CPU_CAP-30,'Curation CPU safety margin'

def controls():
    global JOB
    assert os.name=='nt';k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.GetCurrentProcess.restype=W.HANDLE;proc=k.GetCurrentProcess()
    k.GetProcessAffinityMask.argtypes=[W.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
    k.SetProcessAffinityMask.argtypes=[W.HANDLE,ctypes.c_size_t]
    allowed,system=ctypes.c_size_t(),ctypes.c_size_t();assert k.GetProcessAffinityMask(proc,ctypes.byref(allowed),ctypes.byref(system))
    free=allowed.value&~5;mask=(free&-free) if free else (allowed.value&-allowed.value)
    assert k.SetProcessAffinityMask(proc,mask)
    class Basic(ctypes.Structure):
        _fields_=[('u',ctypes.c_longlong),('j',ctypes.c_longlong),('flags',W.DWORD),('minws',ctypes.c_size_t),('maxws',ctypes.c_size_t),('active',W.DWORD),('aff',ctypes.c_size_t),('priority',W.DWORD),('sched',W.DWORD)]
    class IO(ctypes.Structure):_fields_=[(s,ctypes.c_ulonglong) for s in ('r','w','o','rb','wb','ob')]
    class Extended(ctypes.Structure):_fields_=[('basic',Basic),('io',IO),('pm',ctypes.c_size_t),('jm',ctypes.c_size_t),('peakp',ctypes.c_size_t),('peakj',ctypes.c_size_t)]
    k.CreateJobObjectW.argtypes=[ctypes.c_void_p,W.LPCWSTR];k.CreateJobObjectW.restype=W.HANDLE
    k.SetInformationJobObject.argtypes=[W.HANDLE,ctypes.c_int,ctypes.c_void_p,W.DWORD];k.AssignProcessToJobObject.argtypes=[W.HANDLE,W.HANDLE]
    JOB=k.CreateJobObjectW(None,None);limit=Extended();limit.basic.flags=0x100;limit.pm=3*1024**3
    assert JOB and k.SetInformationJobObject(JOB,9,ctypes.byref(limit),ctypes.sizeof(limit)) and k.AssignProcessToJobObject(JOB,proc)
    return {'cpu_mask':mask,'cpu_cores':1,'memory_cap_bytes':3*1024**3}

def read_selected(indices,columns):
    wanted=np.asarray(sorted(set(map(int,indices))),dtype=np.int64);assert len(wanted) and wanted[0]>=0 and wanted[-1]<2539608
    source=pq.ParquetFile(SOURCES['train'],pre_buffer=False,memory_map=True);assert source.metadata.num_rows==2539608
    offset=0;seen=0
    for rg in range(source.metadata.num_row_groups):
        stop=offset+source.metadata.row_group(rg).num_rows
        lo,hi=np.searchsorted(wanted,[offset,stop]);guard()
        if hi>lo:
            batch_offset=offset
            for batch in source.iter_batches(batch_size=256,row_groups=[rg],columns=columns,use_threads=False):
                a,b=np.searchsorted(wanted,[batch_offset,batch_offset+batch.num_rows]);guard()
                if b>a:
                    selected=batch.take(pa.array(wanted[a:b]-batch_offset))
                    # Only allowlisted rows become Python values; unrelated rows are never used.
                    for idx,r in zip(wanted[a:b],selected.to_pylist()):seen+=1;yield int(idx),r
                batch_offset+=batch.num_rows
            assert batch_offset==stop
        offset=stop
    assert seen==len(wanted)

def read_development(path,columns,allowed):
    source=pq.ParquetFile(path,pre_buffer=False,memory_map=True)
    for rg in range(source.metadata.num_row_groups):
        for batch in source.iter_batches(batch_size=256,row_groups=[rg],columns=columns,use_threads=False):
            guard()
            # ID filtering precedes Python materialization of other columns.
            identifiers=batch.column(batch.schema.get_field_index('molecule_id')).to_pylist()
            positions=[i for i,qid in enumerate(identifiers) if qid in allowed]
            if positions:yield from batch.take(pa.array(positions,type=pa.int64())).to_pylist()

def persist_chem(smiles,record):
    with (STATE/'chemical_cache.jsonl').open('a',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps({'smiles':smiles,**record},ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')

def structures(smiles,with_scaffold=True):
    changed=False
    if smiles not in CHEM_CACHE:
        key=metricmod.metric_key(smiles);raw=metricmod.plain_key(smiles)
        CHEM_CACHE[smiles]={'key':key,'raw':raw,'scaffold':None}
        changed=True
    r=CHEM_CACHE[smiles]
    if with_scaffold and r['key'] and r['scaffold'] is None:
        m=Chem.MolFromSmiles(smiles);Chem.RemoveStereochemistry(m)
        m=metricmod._canon().Canonicalize(m)
        r['scaffold']=Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m),isomericSmiles=False,canonical=True)
        changed=True
    if changed:persist_chem(smiles,r)
    return r

def spectrum(r,identifier):
    mz=np.asarray(r.get('ms2_mzs') or [],dtype='<f8');ints=np.asarray(r.get('ms2_normalized_intensities') or [],dtype='<f8')
    precursor=r.get('precursor_mz');valid=bool(len(mz) and len(mz)==len(ints) and np.isfinite(mz).all() and np.isfinite(ints).all()
        and (mz>0).all() and (ints>=0).all() and float(ints.sum())>0 and precursor is not None and math.isfinite(float(precursor)) and float(precursor)>0)
    ce=r.get('collision_energy_ev');ce=[] if ce is None else [float(v) for v in ce if v is not None and math.isfinite(float(v))]
    out={'spectrum_id':str(identifier),'precursor_mz':float(precursor) if precursor is not None and math.isfinite(float(precursor)) else None,
         'mzs':mz.tolist() if valid else [],'intensities':ints.tolist() if valid else [],'adduct':r['adduct'],
         'collision_energy_ev':ce,'collision_energy_orig_units':r.get('collision_energy_orig_units'),
         'instrument_type':r.get('instrument_type'),'usable':valid}
    if not valid:return out,None,None
    order=np.lexsort((ints,mz));pair=np.column_stack((mz[order],ints[order])).astype('<f8')
    exact=hashlib.sha256(pair.tobytes()).hexdigest();pair[:,1]/=pair[:,1].sum()
    normalized=hashlib.sha256(pair.tobytes()).hexdigest()
    return out,exact,normalized

def worker(nonce):
    global np,pa,pq,Chem,MurckoScaffold,metricmod,CHEM_CACHE
    controlled=controls();save(STATE/'CURATOR_READY.json',{'pid':os.getpid(),'parent_pid':os.getppid(),'nonce':nonce})
    deadline=time.monotonic()+20
    while True:
        if (STATE/'CURATOR_ACK.json').exists() and load(STATE/'CURATOR_ACK.json')=={'pid':os.getpid(),'nonce':nonce}:break
        assert time.monotonic()<deadline,'Supervisor handshake timeout';time.sleep(.05)
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyarrow.csv as pcsv
    from rdkit import Chem,__version__
    from rdkit.Chem.Scaffolds import MurckoScaffold
    sys.path.insert(0,str(ROOT/'tools'));import metric_key as metricmod
    pa.set_cpu_count(1);pa.set_io_thread_count(1);CHEM_CACHE={}
    assert __version__=='2026.03.3' and sha(metricmod.__file__)==HELPER_SHA
    pins={name:{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)} for name,p in SOURCES.items()}
    for name,digest in EXPECTED.items():assert pins[name]['sha256']==digest
    previous=load(DATA/'attempt02/CURATION_LAUNCH.json');previous_freeze=load(DATA/'attempt02/CURATION_FREEZE.json')
    assert previous['total_cpu_seconds']==PRIOR_CPU and previous['code_sha256']==PREVIOUS_CODE_SHA and previous['exit_code']==1
    assert sha(DATA/'attempt02/curate_source.py')==PREVIOUS_CODE_SHA and sha(RESUME_CACHE)==RESUME_CACHE_SHA
    assert previous_freeze['pins']==pins and previous_freeze['helper_sha256']==HELPER_SHA and previous_freeze['protocol_sha256']==sha(PROTOCOL)
    guard()
    frozen={'before_values':True,'pins':pins,'code_sha256':sha(__file__),'protocol_sha256':sha(PROTOCOL),'helper_sha256':HELPER_SHA,'rdkit':__version__,
            'selection_tag':TAG,'proposal_unit':'raw distinct H+ SMILES','proposals_max':4096,'no_refill_after_exclusion':True,
            'fit_spectra_scope':'All H+ roster rows matching proposed raw texts surviving identity/scaffold/spectrum exclusions',
            'dev_scope':'301 equal CSV query sets; query_rows filtered before requesting only normalized_smiles',
            'spectral_duplicate_policy':'sorted float64 pairs exact and sorted float64 pairs after L1; no rounding',
            'acyclic_single_group':True,'truth_not_for_features':True,'cpu_cap_seconds':CPU_CAP,'prior_cpu_seconds':PRIOR_CPU,'controls':controlled,
            'amendment_sha256':sha(AMENDMENT),'resume_cache_sha256':RESUME_CACHE_SHA,'previous_code_sha256':PREVIOUS_CODE_SHA}
    assert not (STATE/'CURATION_FREEZE.json').exists();save(STATE/'CURATION_FREEZE.json',frozen)
    print(json.dumps({'stage':'curation_pins_frozen','cpu_seconds':time.process_time()-CPU0}),flush=True)
    pool_resume={};cache_records=0
    with RESUME_CACHE.open('r',encoding='utf-8') as stream:
        for line in stream:
            cached=json.loads(line);smi=cached.pop('smiles');assert isinstance(smi,str) and smi
            key=cached['key'];assert key is None or (isinstance(key,str) and len(key)==14 and key.isalpha() and key.isupper())
            if cached.get('pool_only'):
                assert smi not in pool_resume or pool_resume[smi]==key
                pool_resume[smi]=key
            else:
                assert set(cached)=={'key','raw','scaffold'}
                assert smi not in CHEM_CACHE or CHEM_CACHE[smi]==cached
                CHEM_CACHE[smi]=cached
            cache_records+=1
    assert cache_records==29530 and len(CHEM_CACHE)==4398 and len(pool_resume)==25132
    assert not (set(CHEM_CACHE)&set(pool_resume))
    print(json.dumps({'stage':'chemical_cache_restored','structure_records':len(CHEM_CACHE),'pool_records':len(pool_resume),'cpu_seconds':time.process_time()-CPU0}),flush=True)
    t=pcsv.read_csv(SOURCES['truth_csv'],convert_options=pcsv.ConvertOptions(include_columns=['query','key'],column_types={'query':pa.string(),'key':pa.string()})).to_pylist()
    cat=pcsv.read_csv(SOURCES['catalog_csv'],convert_options=pcsv.ConvertOptions(include_columns=['query'],column_types={'query':pa.string()})).to_pylist()
    truth={r['query']:r['key'] for r in t};assert len(t)==len(truth)==301 and set(truth)=={r['query'] for r in cat} and len(cat)==301
    assert len(set(truth.values()))==301 and all(isinstance(k,str) and len(k)==14 and k.isalpha() and k.isupper() for k in truth.values())
    mapping=load(SOURCES['query_rows']);selected_mapping={qid:mapping[qid] for qid in truth};del mapping
    assert all(isinstance(v,list) and v for v in selected_mapping.values())
    truth_indices={int(i) for v in selected_mapping.values() for i in v}
    truth_rows=dict(read_selected(truth_indices,['normalized_smiles']))
    truth_info={};dev_aliases=set();dev_scaffolds=set()
    for qid in sorted(truth):
        scaffolds=set()
        for idx in selected_mapping[qid]:
            guard();smi=truth_rows[int(idx)]['normalized_smiles'];s=structures(smi)
            assert s['key']==truth[qid] and s['scaffold'] is not None
            scaffolds.add(s['scaffold']);dev_aliases.update(v for v in (s['key'],s['raw']) if v)
        assert len(scaffolds)==1;scaffold=scaffolds.pop();dev_scaffolds.add(scaffold)
        truth_info[qid]={'key':truth[qid],'scaffold':scaffold,'family':scaffold or 'ACYCLIC'}
    del truth_rows
    families=sorted({r['family'] for r in truth_info.values()});groups={q:families.index(r['family']) for q,r in truth_info.items()}
    print(json.dumps({'stage':'dev_structure_isolation_ready','identities':301,'families':len(families),'cpu_seconds':time.process_time()-CPU0}),flush=True)
    # Development identities remain separate from query/candidate feature inputs.
    dev_views={q:[] for q in truth};dev_exact=set();dev_normalized=set();dev_invalid=0
    qcolumns=['molecule_id','spectrum_id','ms2_mzs','ms2_normalized_intensities','precursor_mz','adduct','collision_energy_ev','collision_energy_orig_units','instrument_type']
    queries=list(read_development(SOURCES['queries'],qcolumns,set(truth)))
    print(json.dumps({'stage':'dev_spectra_loaded','cpu_seconds':time.process_time()-CPU0}),flush=True)
    assert len(queries)==1452 and {r['molecule_id'] for r in queries}==set(truth)
    for r in queries:
        if r['adduct']!=HPLUS:continue
        view,a,b=spectrum(r,r['spectrum_id']);dev_views[r['molecule_id']].append(view);dev_invalid+=not view['usable']
        if a:dev_exact.add(a);dev_normalized.add(b)
    with np.load(SOURCES['roster'],allow_pickle=False) as roster:indices=np.asarray(roster['row'],dtype=np.int64)
    assert indices.shape==(85154,) and (indices>=0).all() and (indices<2539608).all()
    raw_rows=C.defaultdict(list)
    for idx,r in read_selected(indices,['normalized_smiles','adduct']):
        if r['adduct']==HPLUS and isinstance(r['normalized_smiles'],str) and r['normalized_smiles']:
            raw_rows[r['normalized_smiles']].append(idx)
    proposals=sorted(raw_rows,key=lambda s:(hash_text(TAG+'|'+s),s))[:4096]
    print(json.dumps({'stage':'raw_proposals_selected','proposals':len(proposals),'cpu_seconds':time.process_time()-CPU0}),flush=True)
    counts=C.Counter();by_key={};row_to_key={};source_smiles_count=len(raw_rows)
    for smi in proposals:
        guard();s=structures(smi)
        if not s['key'] or s['scaffold'] is None:counts['proposal_parse_unknown']+=1;continue
        if s['key'] in dev_aliases or s['raw'] in dev_aliases:counts['proposal_identity_excluded']+=1;continue
        if s['scaffold'] in dev_scaffolds:counts['proposal_scaffold_excluded']+=1;continue
        key=s['key']
        if key not in by_key:by_key[key]={'id':key,'key':key,'scaffold':s['scaffold'],'smiles':smi,'spectra':[]}
        else:assert by_key[key]['scaffold']==s['scaffold'];counts['proposal_metric_alias_collapses']+=1
        for idx in raw_rows[smi]:row_to_key[idx]=key
    excluded_duplicates=set();invalid_train=0
    print(json.dumps({'stage':'fit_structures_isolated','identities':len(by_key),'allowed_spectral_rows':len(row_to_key),'cpu_seconds':time.process_time()-CPU0}),flush=True)
    spectral_columns=['precursor_mz','ms2_mzs','ms2_normalized_intensities','adduct','collision_energy_ev','collision_energy_orig_units','instrument_type']
    if row_to_key:
        for idx,r in read_selected(row_to_key,spectral_columns):
            guard();assert r['adduct']==HPLUS
            view,a,b=spectrum(r,'train_row:'+str(idx));key=row_to_key[idx];by_key[key]['spectra'].append(view)
            invalid_train+=not view['usable']
            if a in dev_exact or b in dev_normalized:excluded_duplicates.add(key)
    counts['identities_excluded_spectral_duplicate']=len(excluded_duplicates)
    for key in excluded_duplicates:del by_key[key]
    no_valid={k for k,r in by_key.items() if not any(s['usable'] for s in r['spectra'])}
    for key in no_valid:del by_key[key]
    counts['identities_without_usable_view']=len(no_valid)
    fit=sorted(by_key.values(),key=lambda r:(hash_text(TAG+'|'+r['key']),r['key']))
    assert len(fit)<=len(proposals)<=4096
    assert not ({r['key'] for r in fit}&dev_aliases) and not ({r['scaffold'] for r in fit}&dev_scaffolds)
    print(json.dumps({'stage':'fit_curated','proposed_raw_texts':len(proposals),'fit_identities':len(fit),'cpu_seconds':time.process_time()-CPU0}),flush=True)
    # No truth insertion, rank-based selection or chemistry-dependent pool expansion.
    pool_rows=list(read_development(SOURCES['pool'],['molecule_id','baseline_rank','smiles','key'],set(truth)))
    assert len(pool_rows)==30743 and {r['molecule_id'] for r in pool_rows}==set(truth)
    pools={q:[] for q in truth};seen={q:set() for q in truth};pool_invalid=0;pool_changed=0;pool_dups=0
    pool_key_cache={**pool_resume,**{s:r['key'] for s,r in CHEM_CACHE.items()}}
    for r in sorted(pool_rows,key=lambda r:(r['molecule_id'],r['baseline_rank'],hash_text(r['smiles'] or ''))):
        guard();smi=r['smiles']
        if isinstance(smi,str) and smi and smi not in pool_key_cache:
            pool_key_cache[smi]=metricmod.metric_key(smi)
            persist_chem(smi,{'key':pool_key_cache[smi],'pool_only':True})
        key=pool_key_cache.get(smi) if isinstance(smi,str) and smi else None
        token=key or ('INVALID:'+hash_text(smi or ''));qid=r['molecule_id']
        if token in seen[qid]:pool_dups+=1;continue
        seen[qid].add(token);pool_invalid+=key is None;pool_changed+=bool(key and key!=r['key'])
        pools[qid].append({'key':key or token,'smiles':smi or '', 'baseline_rank':int(r['baseline_rank'])})
    guard()
    jsonl(DATA/'curated_train.jsonl',fit)
    jsonl(DATA/'dev_queries.jsonl',({'id':q,'spectra':dev_views[q]} for q in sorted(truth)))
    jsonl(DATA/'dev_pool.jsonl',({'id':q,'candidates':pools[q]} for q in sorted(truth)))
    save(DATA/'dev_truth.json',truth_info);save(DATA/'dev_groups.json',groups)
    artifacts=('curated_train.jsonl','dev_queries.jsonl','dev_pool.jsonl','dev_truth.json','dev_groups.json')
    manifest={'inputs':pins,'freeze_sha256':sha(STATE/'CURATION_FREEZE.json'),'state_directory':str(STATE.relative_to(HERE)),'artifacts':{n:{'sha256':sha(DATA/n),'bytes':(DATA/n).stat().st_size} for n in artifacts},
              'selection_tag':TAG,'source_raw_hplus_texts':source_smiles_count,'raw_proposals':len(proposals),'no_refill':True,
              'fit_identity_count':len(fit),'development_identities':301,'truth_smiles_training_rows_read':len(truth_indices),
              'truth_spectra_newly_read':0,'global_identity_maps_read':False,'source_models_read':False}
    save(DATA/'curation_manifest.json',manifest)
    result={'status':'COMPLETE','raw_proposals':len(proposals),'fit_identities':len(fit),
            'fit_spectra':sum(len(r['spectra']) for r in fit),'dev_identities':301,'dev_hplus_views':sum(map(len,dev_views.values())),
            'dev_without_hplus':sum(not v for v in dev_views.values()),'dev_murcko_groups':len(families),
            'dev_has_acyclic_group':'' in dev_scaffolds,'dev_pool_input_rows':30743,'dev_pool_output_candidates':sum(map(len,pools.values())),
            'dev_pool_metric_duplicates':pool_dups,'dev_pool_invalid_keys':pool_invalid,'dev_pool_metric_key_changes':pool_changed,
            'train_unusable_views':invalid_train,'dev_unusable_views':dev_invalid,'selection_counts':dict(counts),
            'global_identity_maps_read':False,'models_read':False,'training_run':False,'source_unknown_exposure_Bstar':True,
            'curation_manifest_sha256':sha(DATA/'curation_manifest.json'),'freeze_sha256':sha(STATE/'CURATION_FREEZE.json'),
            'worker_cpu_seconds':time.process_time()-CPU0,'prior_cpu_seconds':PRIOR_CPU,'cpu_cap_seconds':CPU_CAP,
            'reused_structure_cache_records':4398,'reused_pool_cache_records':25132,'wall_seconds':time.monotonic()-WALL0,'controls':controlled}
    assert sha(__file__)==frozen['code_sha256'] and sha(PROTOCOL)==frozen['protocol_sha256'] and sha(AMENDMENT)==frozen['amendment_sha256']
    save(HERE/'CURATION_SUMMARY.json',result);print(json.dumps(result),flush=True)

def launcher():
    control=controls();DATA.mkdir(exist_ok=True);STATE.mkdir(exist_ok=True)
    for n in ('CURATOR_READY.json','CURATOR_ACK.json','CURATION_FREEZE.json','CURATION_LAUNCH.json'):
        assert not (STATE/n).exists(),'Preserve prior curation attempt'
    nonce=uuid.uuid4().hex
    with (STATE/'curator_stdout.log').open('x') as out,(STATE/'curator_stderr.log').open('x') as err:
        proc=subprocess.Popen([sys.executable,'-B','-X','utf8',str(__file__),'--worker',nonce],cwd=str(ROOT),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
        deadline=time.monotonic()+20
        while not (STATE/'CURATOR_READY.json').exists():
            assert proc.poll() is None,'Worker ended before handshake';assert time.monotonic()<deadline;time.sleep(.05)
        ready=load(STATE/'CURATOR_READY.json');assert ready['nonce']==nonce and (ready['pid']==proc.pid or ready['parent_pid']==proc.pid)
        k=ctypes.WinDLL('kernel32',use_last_error=True);k.OpenProcess.argtypes=[W.DWORD,W.BOOL,W.DWORD];k.OpenProcess.restype=W.HANDLE
        k.GetProcessTimes.argtypes=[W.HANDLE]+[ctypes.POINTER(ctypes.c_ulonglong)]*4;k.TerminateProcess.argtypes=[W.HANDLE,W.UINT]
        handle=k.OpenProcess(0x1000|0x100000|1,False,ready['pid']);assert handle
        def process_cpu(h):
            a,b,c,d=(ctypes.c_ulonglong() for _ in range(4));assert k.GetProcessTimes(h,ctypes.byref(a),ctypes.byref(b),ctypes.byref(c),ctypes.byref(d));return (c.value+d.value)/1e7
        save(STATE/'CURATOR_ACK.json',{'pid':ready['pid'],'nonce':nonce});stopped=None;last_total=0.
        while proc.poll() is None:
            worker_cpu=process_cpu(handle);redirector_cpu=process_cpu(int(proc._handle)) if ready['pid']!=proc.pid else 0.
            last_total=worker_cpu+redirector_cpu+time.process_time()-CPU0
            if PRIOR_CPU+last_total>=CPU_CAP-20 and not (STATE/'CURATION_PAUSE_REQUEST.json').exists():save(STATE/'CURATION_PAUSE_REQUEST.json',{'reason':'CPU_safety_margin'})
            if PRIOR_CPU+last_total>=CPU_CAP-10:k.TerminateProcess(handle,124);stopped='CPU_WATCHDOG';break
            time.sleep(.25)
        code=proc.wait();worker_cpu=process_cpu(handle);redirector_cpu=process_cpu(int(proc._handle)) if ready['pid']!=proc.pid else 0.
        total=worker_cpu+redirector_cpu+time.process_time()-CPU0
        receipt={'exit_code':code,'stop_reason':stopped,'worker_pid':ready['pid'],'redirector_pid':proc.pid,'nonce_verified':True,
                 'cpu_cap_seconds':CPU_CAP,'worker_cpu_seconds':worker_cpu,'redirector_cpu_seconds':redirector_cpu,
                 'supervisor_cpu_seconds':time.process_time()-CPU0,'attempt_cpu_seconds':total,'prior_cpu_seconds':PRIOR_CPU,'total_cpu_seconds':PRIOR_CPU+total,'controls':control,
                 'code_sha256':sha(__file__)}
        save(STATE/'CURATION_LAUNCH.json',receipt)
        print(json.dumps({k:v for k,v in receipt.items() if k not in ('worker_pid','redirector_pid')}),flush=True)
        if code!=0 or stopped:raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--execute',action='store_true');args=p.parse_args()
    try:
        if args.worker:worker(args.worker)
        else:assert args.execute,'Explicit --execute required after review';launcher()
    except Exception as error:
        import traceback
        print(json.dumps({'status':'CURATION_INCOMPLETE','error_type':type(error).__name__,'detail':'No chemical identity printed; preserve private artifacts.'}),flush=True)
        print(json.dumps({'sanitized_stack':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(error.__traceback__)]}),flush=True)
        if type(error).__name__=='ArrowMemoryError':
            allocations=re.findall(r'(?:size\s*=\s*|allocate\s+)(\d+)',str(error),flags=re.I)
            print(json.dumps({'allocation_bytes':[int(n) for n in allocations]}),flush=True)
        raise SystemExit(1)
