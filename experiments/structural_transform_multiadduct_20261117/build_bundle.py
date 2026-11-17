"""TS03 all-view duplicate check; conditional portable no-structure model bundle."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import collections,ctypes,hashlib,itertools,json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data';OUT=DATA/'bundle'
ROSTER=ROOT/'experiments/allowed_roster_metadata_20261117'
DEV_HASH=ROSTER/'data/dev_all_adduct_hashes.json'
DEV_SHA='0706a2e40bbdad2d81188859fb0d12023d764cc748d7907f2c137cf22d70585f'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
PRIOR=0.0

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)

def rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():yield json.loads(line)

def guard():
    if PRIOR+time.process_time()-CPU0+150+10>=1800:raise TimeoutError('TS03 cumulative budget with auditor reserve')

def acq_code(s):
    instrument=str(s.get('instrument_type') or '').strip().casefold()
    units=str(s.get('collision_energy_orig_units') or '').strip().casefold()
    adduct=str(s.get('adduct') or '');ce=s.get('collision_energy_ev') or []
    if not s.get('usable') or not s.get('ce_metadata_complete',True) or not instrument or not adduct or units!='ev' or not ce:return None
    if any(v is None or not np.isfinite(v) or v<0 for v in ce):return None
    return json.dumps([instrument,adduct,sorted(float(v) for v in ce),'ev'],separators=(',',':'))

def main():
    global PRIOR
    controls=limits.resource_limits()
    if controls['original_mask']&4:
        k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p
        k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        assert k.SetProcessAffinityMask(k.GetCurrentProcess(),4);controls['logical_cpu']=2
    assert not (HERE/'BUNDLE_FREEZE.json').exists(),'Preserve previous attempt'
    summary=json.loads((HERE/'SUMMARY.json').read_text(encoding='utf-8'))
    assert summary['status'] in ('COMPLETE_GATE_PASS','COMPLETE_DATA_INSUFFICIENT')
    freeze=json.loads((HERE/'FREEZE.json').read_text(encoding='utf-8'))
    assert sha(HERE/'FREEZE.json')==summary['freeze_sha256']
    assert sha(HERE/'run.py')==freeze['code_sha256'] and sha(HERE/'PROTOCOL.txt')==freeze['protocol_sha256']
    for name,digest in summary['outputs'].items():assert sha(DATA/name)==digest
    receipt=json.loads((ROSTER/'DEV_HASH_SUMMARY.json').read_text(encoding='utf-8'))
    assert receipt['status']=='COMPLETE_HASH_ONLY_EXCLUSION' and receipt['identities']==301 and receipt['views']==1452
    assert receipt['invalid_views']==0 and receipt['cpu_seconds']==0.734375
    assert sha(DEV_HASH)==DEV_SHA==receipt['output_sha256']
    assert sha(ROSTER/'DEV_HASH_FREEZE.json')==receipt['freeze_sha256']
    PRIOR=summary['measured_phase_cpu_seconds']+receipt['cpu_seconds']
    source_paths={'census_summary':HERE/'SUMMARY.json','census_freeze':HERE/'FREEZE.json',
                  'dev_hashes':DEV_HASH,'dev_hash_receipt':ROSTER/'DEV_HASH_SUMMARY.json',
                  'dev_hash_freeze':ROSTER/'DEV_HASH_FREEZE.json',
                  'hplus_spectra':ROSTER/'data/hplus_spectra.jsonl',
                  'other_spectra':ROSTER/'data/other_adduct_spectra.jsonl'}
    pins={k:sha(v) for k,v in source_paths.items()}
    assert pins['hplus_spectra']==freeze['source_hashes']['hplus_spectra']
    assert pins['other_spectra']==freeze['source_hashes']['spectra']
    bundlefreeze={'source_hashes':pins,'protocol_sha256':sha(HERE/'BUNDLE_PROTOCOL.txt'),
                  'code_sha256':sha(__file__),'before_hash_matching':True,'prior_measured_cpu_seconds':PRIOR,
                  'audit_cpu_reserved':150,'unmeasured_margin_reserved':10,'phase_cpu_cap':1800,'controls':controls}
    save(HERE/'BUNDLE_FREEZE.json',bundlefreeze)
    guard()
    dev=json.loads(DEV_HASH.read_text(encoding='utf-8'))
    assert len(dev['exact'])==1452 and len(dev['l1'])==1452
    forbidden={'exact:'+h for h in dev['exact']}|{'l1:'+h for h in dev['l1']}
    nodes=list(rows(DATA/'identities.jsonl'));assert len(nodes)==summary['retained_identities']
    assert [n['index'] for n in nodes]==list(range(len(nodes)))
    matches=[i for i,n in enumerate(nodes) if forbidden.intersection(n['duplicate_hashes'])]
    dup={'status':'PASS_UNCHANGED_POPULATION_AND_PARTITION' if not matches else 'STOP_REPARTITION_REQUIRED',
         'checked_identities':len(nodes),'dev_views':1452,'dev_identities':301,'matched_retained_identities':len(matches),
         'census_gate_pass':summary['gate_pass'],'partition_changed':False,
         'cpu_seconds_process':time.process_time()-CPU0,'measured_phase_cpu_seconds':PRIOR+time.process_time()-CPU0,
         'census_summary_sha256':pins['census_summary'],'dev_hashes_sha256':DEV_SHA,'gpu_used':False}
    save(HERE/'ALL_VIEW_DUPLICATE_CHECK.json',dup)
    if matches or not summary['gate_pass']:
        save(HERE/'BUNDLE_SUMMARY.json',{**dup,'status':'NO_BUNDLE_REPARTITION_REQUIRED' if matches else 'NO_BUNDLE_CENSUS_GATE_FAILED'})
        print(json.dumps(dup),flush=True);return
    OUT.mkdir(exist_ok=False)
    acquisitions=sorted({a for n in nodes for a in n['acquisitions']});acq_index={a:i for i,a in enumerate(acquisitions)}
    adducts=sorted({json.loads(a)[1] for a in acquisitions});assert len(adducts)==7
    adduct_index={a:i for i,a in enumerate(adducts)}
    acq_meta=np.zeros((len(acquisitions),15),np.float32)
    for i,a in enumerate(acquisitions):
        inst,adduct,ce,units=json.loads(a);assert units=='ev'
        acq_meta[i,:min(4,len(ce))]=np.asarray(ce[:4])/100
        acq_meta[i,4:8]=[len(ce)/8,float(len(ce)>1),float(inst=='timstof'),float(inst!='timstof')]
        acq_meta[i,8+adduct_index[adduct]]=1
    row_identity={}
    for i,n in enumerate(nodes):
        for row in n['spectrum_rows']:
            assert row not in row_identity;row_identity[row]=i
    ordered_rows=sorted(row_identity);row_slot={r:i for i,r in enumerate(ordered_rows)};vmax=len(ordered_rows)
    mz=np.zeros((vmax,96),np.float64);intensity=np.zeros((vmax,96),np.float32);mask=np.zeros((vmax,96),bool)
    precursor=np.zeros(vmax,np.float64);identity=np.zeros(vmax,np.int32);acquisition=np.zeros(vmax,np.int32)
    adduct_id=np.zeros(vmax,np.int8);fraction=np.zeros(vmax,np.float32);count=np.zeros(vmax,np.int32);valid=np.zeros(vmax,bool)
    seen=set()
    for r in itertools.chain(rows(source_paths['hplus_spectra']),rows(source_paths['other_spectra'])):
        guard();row=r['row']
        if row not in row_slot:continue
        assert row not in seen;seen.add(row);slot=row_slot[row];i=row_identity[row];s=r['spectrum'];code=acq_code(s)
        if code is None:continue
        assert code in nodes[i]['acquisitions']
        masses=np.asarray(s['mzs'],np.float64);weights=np.asarray(s['intensities'],np.float64)
        assert len(masses)==len(weights)>0 and np.isfinite(masses).all() and np.isfinite(weights).all()
        assert (masses>0).all() and (weights>=0).all() and weights.sum()>0
        original=np.arange(len(masses));keep=np.lexsort((original,masses,-weights))[:96]
        keep=keep[np.lexsort((keep,masses[keep]))];klen=len(keep);total=weights[keep].sum();assert total>0
        mz[slot,:klen]=masses[keep];intensity[slot,:klen]=weights[keep]/total;mask[slot,:klen]=True
        precursor[slot]=float(s['precursor_mz']);assert np.isfinite(precursor[slot]) and precursor[slot]>0
        identity[slot]=i;acquisition[slot]=acq_index[code];adduct_id[slot]=adduct_index[s['adduct']]
        fraction[slot]=total/weights.sum();count[slot]=len(masses);valid[slot]=True
    assert seen==set(ordered_rows)
    np.savez(OUT/'spectra.npz',mz=mz[valid],intensity=intensity[valid],mask=mask[valid],precursor=precursor[valid],
             identity=identity[valid],acquisition=acquisition[valid],adduct_id=adduct_id[valid],acquisition_meta=acq_meta,
             retained_intensity_fraction=fraction[valid],original_peak_count=count[valid])
    compkeys=sorted({n['component'] for n in nodes});compidx={c:i for i,c in enumerate(compkeys)}
    component=np.asarray([compidx[n['component']] for n in nodes],np.int32)
    split=np.asarray([int(n['split']=='heldout') for n in nodes],np.int8)
    role=np.asarray([{'fit':0,'anchor':1,'query':2}[n['role']] for n in nodes],np.int8)
    opportunities=json.loads((DATA/'query_opportunities.json').read_text(encoding='utf-8'))
    queries=np.asarray([r['index'] for r in opportunities if r['eligible']],np.int32)
    assert len(queries)==summary['eligible_heldout_queries'] and (role[queries]==2).all()
    np.savez(OUT/'identity_metadata.npz',component=component,split=split,role=role,evaluation_queries=queries)
    pairs=np.load(DATA/'compatible_positive_pairs.npy',allow_pickle=False)
    assert (split[pairs[:,0]]==split[pairs[:,1]]).all() and (component[pairs[:,0]]==component[pairs[:,1]]).all()
    train=pairs[split[pairs[:,0]]==0];heldout=pairs[split[pairs[:,0]]==1]
    assert len(train)==summary['train_positive_pairs_compatible']
    pair_index={tuple(map(int,p)):i for i,p in enumerate(train)};allcores=collections.defaultdict(dict)
    for r in rows(DATA/'parents.jsonl'):
        guard()
        for core,var in r['decompositions']:allcores[core].setdefault(r['index'],set()).add(var)
    core_lists=[[] for _ in train]
    for core_id,(core,bucket) in enumerate(sorted(allcores.items())):
        guard()
        for i,j in itertools.combinations(sorted(bucket),2):
            p=pair_index.get((i,j))
            if p is not None and any(a!=b for a in bucket[i] for b in bucket[j]):core_lists[p].append(core_id)
    assert all(core_lists) and len({c for group in core_lists for c in group})==summary['train_positive_core_port_signatures']
    offsets=np.zeros(len(train)+1,np.int64);offsets[1:]=np.cumsum([len(g) for g in core_lists])
    core_ids=np.asarray([c for group in core_lists for c in group],np.int32)
    np.savez(OUT/'train_labels.npz',positive_pairs=train,pair_component=component[train[:,0]],core_offsets=offsets,core_ids=core_ids)
    np.savez(OUT/'eval_labels.npz',positive_pairs=heldout)
    for name,path in source_paths.items():assert sha(path)==pins[name]
    assert sha(__file__)==bundlefreeze['code_sha256'] and sha(HERE/'BUNDLE_PROTOCOL.txt')==bundlefreeze['protocol_sha256']
    files={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in OUT.iterdir() if p.is_file()}
    manifest={'status':'COMPLETE_NO_MODEL_SCORES','source_gate_summary_sha256':pins['census_summary'],
              'gate_path':str((HERE/'SUMMARY.json').relative_to(ROOT)),'files':files,'adduct_order':adducts,
              'all_view_duplicate_check_sha256':sha(HERE/'ALL_VIEW_DUPLICATE_CHECK.json'),
              'identities':len(nodes),'spectral_views':int(valid.sum()),'training_pairs':len(train),
              'eligible_queries':len(queries),'heldout_query_identities':int((role==2).sum()),
              'anchor_identities':int((role==1).sum()),'structure_features':False,'fitted_weights':False}
    save(OUT/'bundle_manifest.json',manifest)
    elapsed=time.process_time()-CPU0;guard()
    result={'status':'COMPLETE_BUNDLE_NO_MODEL_SCORES','identities':len(nodes),'spectral_views':int(valid.sum()),
            'views_excluded_missing_acquisition':int((~valid).sum()),'train_pairs':len(train),'eligible_queries':len(queries),
            'views_top96_truncated':int((count[valid]>96).sum()),'retained_fraction_mean':float(fraction[valid].mean()),
            'retained_fraction_min':float(fraction[valid].min()),'adduct_order':adducts,
            'cpu_seconds_process':elapsed,'prior_measured_cpu_seconds':PRIOR,'measured_phase_cpu_seconds':PRIOR+elapsed,
            'audit_cpu_reserved':150,'unmeasured_margin_reserved':10,'wall_seconds':time.monotonic()-WALL0,
            'memory':limits.memory(),'manifest_sha256':sha(OUT/'bundle_manifest.json'),'bundle_freeze_sha256':sha(HERE/'BUNDLE_FREEZE.json'),
            'gpu_used':False,'new_cloud_usd':0}
    save(HERE/'BUNDLE_SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        result={'status':'TECH_INCOMPLETE_NO_FIT','error_type':type(e).__name__,
                'cpu_seconds_process':time.process_time()-CPU0,'prior_measured_cpu_seconds':PRIOR,
                'measured_phase_cpu_seconds':PRIOR+time.process_time()-CPU0,'partial_files_preserved':True,'gpu_used':False}
        save(HERE/'BUNDLE_SUMMARY.json',result);print(json.dumps(result),flush=True);raise
