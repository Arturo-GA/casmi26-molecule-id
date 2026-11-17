"""TG02 reference structure association control, no query values or peaks."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import collections,ctypes,hashlib,json,sys
from pathlib import Path
import numpy as np
from rdkit import rdBase
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
TS3=ROOT/'experiments/structural_transform_multiadduct_20261117';BUNDLE=TS3/'data/bundle'
TG=ROOT/'experiments/transform_compositional_generator_20261117'
sys.path.insert(0,str(TG));import generator as gen
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
BUNDLE_SHA='29c8269685e7877077e4e8c5800a6256d2e0091ca5e97d24651fff28ad165cfd'
STATE={'stage':'initializing','references_completed':0}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)

def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():yield json.loads(line)

def guard():
    if time.process_time()-CPU0>=250:raise TimeoutError('TG02 reference preparation300CPU cap with margin')

def main():
    assert rdBase.rdkitVersion=='2026.03.3';controls=limits.resource_limits()
    if controls['original_mask']&4:
        k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p
        k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        assert k.SetProcessAffinityMask(k.GetCurrentProcess(),4);controls['logical_cpu']=2
    assert not (HERE/'REFERENCE_FREEZE.json').exists(),'Preserve attempts and CPU'
    DATA.mkdir(exist_ok=True);assert sha(BUNDLE/'bundle_manifest.json')==BUNDLE_SHA
    bm=read(BUNDLE/'bundle_manifest.json');cs=read(TS3/'SUMMARY.json');vf=read(TG/'FREEZE.json')
    assert sha(TG/'generator.py')==vf['generator_sha256']
    assert sha(ROOT/'tools/metric_key.py')==vf['metric_helper_sha256']
    assert cs['retained_identities']==52189 and cs['retained_spectral_rows']==85142
    assert sha(TS3/'ALL_VIEW_DUPLICATE_CHECK.json')==bm['all_view_duplicate_check_sha256']
    assert read(TS3/'ALL_VIEW_DUPLICATE_CHECK.json')['status']=='PASS_UNCHANGED_POPULATION_AND_PARTITION'
    sources={'parents':TS3/'data/parents.jsonl','identities':TS3/'data/identities.jsonl',
             'spectra_metadata':BUNDLE/'spectra.npz','bundle_manifest':BUNDLE/'bundle_manifest.json',
             'census_summary':TS3/'SUMMARY.json','generator':TG/'generator.py','vocab_freeze':TG/'FREEZE.json'}
    for name in ('parents','identities'):assert sha(sources[name])==cs['outputs'][name+'.jsonl']
    assert sha(sources['spectra_metadata'])==bm['files']['spectra.npz']['sha256']
    pins={k:sha(p) for k,p in sources.items()}
    freeze={'before_reference_values':True,'source_hashes':pins,'code_sha256':sha(__file__),
            'protocol_sha256':sha(HERE/'REFERENCE_PROTOCOL.txt'),'controls':controls,
            'tag':'TG02|structure-permutation|','cpu_cap_seconds':300,'worker_guard_seconds':250,
            'reference_and_generation_combined_cap':1500,'query_values_read':False,'spectral_peaks_read':False,'gpu_used':False}
    save(HERE/'REFERENCE_FREEZE.json',freeze);gen.cuts.guard=guard
    with np.load(sources['spectra_metadata'],allow_pickle=False) as z:
        identity=z['identity'];precursor=z['precursor'];adduct=z['adduct_id']
    obs=collections.defaultdict(list)
    for i,p,a in zip(identity,precursor,adduct):obs[int(i)].append({'precursor_mz':float(p),'adduct':bm['adduct_order'][int(a)]})
    n=52189;measured=np.full(n,np.nan,np.float64);structure=np.full(n,np.nan,np.float64)
    domain=np.zeros(n,bool);mass_ok=np.zeros(n,bool);group_id=np.full(n,-1,np.int32)
    groups=collections.defaultdict(list);reason_counts=collections.Counter();keys=[];acquisition_hashes=[]
    STATE['stage']='neutral_formula_and_exact_acquisition_groups'
    with (DATA/'reference_domains.jsonl').open('x',encoding='utf-8',buffering=1) as out:
        for i,(node,parent) in enumerate(zip(rows(sources['identities']),rows(sources['parents']),strict=True)):
            guard();assert node['index']==parent['index']==i and node['key']==parent['key'];keys.append(node['key'])
            acq=tuple(sorted(node['acquisitions']));acquisition_hashes.append(gen.digest('|'.join(acq)))
            mass_reason=None;domain_reason=None
            try:_,measured[i]=gen.mass_context(obs[i]);mass_ok[i]=True
            except gen.OutsideDomain as e:mass_reason=str(e);reason_counts['mass_'+mass_reason]+=1
            try:
                canonical,comp,structure[i]=gen.neutral_inventory(parent['parent']);assert canonical==parent['parent']
                domain[i]=True;groups[tuple(sorted(comp.items())),acq].append(i)
            except gen.OutsideDomain as e:domain_reason=str(e);reason_counts['structure_'+domain_reason]+=1
            out.write(json.dumps({'identity':i,'structure_domain_ok':bool(domain[i]),'mass_context_ok':bool(mass_ok[i]),
                                  'structure_reason':domain_reason,'mass_reason':mass_reason},separators=(',',':'))+'\n')
            STATE['references_completed']=i+1
            if (i+1)%2000==0:save(HERE/'REFERENCE_PROGRESS.json',{**STATE,'cpu_seconds':time.process_time()-CPU0})
    assert STATE['references_completed']==n and len(set(keys))==n and set(obs)==set(range(n))
    permutation=np.arange(n,dtype=np.int32);sizes=[]
    with (DATA/'reference_groups.jsonl').open('x',encoding='utf-8') as out:
        for gid,(signature,members) in enumerate(sorted(groups.items())):
            guard();order=sorted(members,key=lambda i:gen.digest('TG02|structure-permutation|'+str(i)))
            for i in order:group_id[i]=gid
            if len(order)>=2:
                for j,i in enumerate(order):permutation[i]=order[(j+1)%len(order)]
            sizes.append(len(order))
            out.write(json.dumps({'group':gid,'formula_elements':signature[0],'acquisition_signatures':signature[1],
                                  'hash_ordered_members':order},separators=(',',':'))+'\n')
    assert np.array_equal(np.sort(permutation),np.arange(n))
    moved=permutation!=np.arange(n)
    assert all(keys[i]!=keys[int(permutation[i])] for i in np.flatnonzero(moved))
    assert np.array_equal(group_id[moved],group_id[permutation[moved]])
    assert all(acquisition_hashes[i]==acquisition_hashes[int(permutation[i])] for i in np.flatnonzero(moved))
    assert np.allclose(structure[moved],structure[permutation[moved]],atol=1e-9,rtol=0)
    assert (domain[moved]&domain[permutation[moved]]).all()
    np.savez(DATA/'reference_metadata.npz',identity_global=np.arange(n,dtype=np.int32),
             neutral_mass_measured=measured,neutral_mass_structure=structure,structure_domain_ok=domain,
             mass_context_ok=mass_ok,structure_permutation=permutation,group_id=group_id)
    for name,p in sources.items():assert sha(p)==pins[name]
    assert sha(__file__)==freeze['code_sha256'] and sha(HERE/'REFERENCE_PROTOCOL.txt')==freeze['protocol_sha256'];guard()
    files={p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in DATA.iterdir() if p.is_file()}
    manifest={'status':'READY_REFERENCE_CONTROL_NO_QUERY_VALUES','files':files,'reference_bundle_manifest_sha256':BUNDLE_SHA,
              'reference_bundle_path':str(BUNDLE.relative_to(ROOT)),'source_parents_sha256':pins['parents'],
              'source_identities_sha256':pins['identities'],'references':n,'spectral_views':85142,
              'reference_freeze_sha256':sha(HERE/'REFERENCE_FREEZE.json')}
    save(DATA/'reference_manifest.json',manifest)
    result={'status':manifest['status'],'references':n,'spectral_views':85142,'structure_domain_valid':int(domain.sum()),
            'mass_context_valid':int(mass_ok.sum()),'both_valid':int((domain&mass_ok).sum()),
            'formula_acquisition_groups':len(groups),'groups_at_least_two':sum(s>=2 for s in sizes),
            'singleton_valid_references':sum(s==1 for s in sizes),'structural_assignments_changed':int(moved.sum()),
            'no_self_assignment_in_multi_member_group':True,'bijective':True,'reason_counts':dict(reason_counts),
            'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,'memory':limits.memory(),
            'manifest_sha256':sha(DATA/'reference_manifest.json'),'reference_freeze_sha256':sha(HERE/'REFERENCE_FREEZE.json'),
            'query_values_read':False,'spectral_peaks_read':False,'queries_effective_not_yet_measured':True,
            'gpu_used':False,'cloud_usd':0}
    save(HERE/'REFERENCE_SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        result={**STATE,'status':'TECH_INCOMPLETE_NO_CONTROL_CLAIM','error_type':type(e).__name__,
                'cpu_seconds':time.process_time()-CPU0,'partial_files_preserved':True,'query_values_read':False,'gpu_used':False}
        save(HERE/'REFERENCE_SUMMARY.json',result);print(json.dumps(result),flush=True);raise
