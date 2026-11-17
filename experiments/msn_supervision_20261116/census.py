"""Census explicit MSn metadata; never rank spectra or infer a peak-derived edge."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import collections as C
import ctypes
from ctypes import wintypes
import hashlib, json, math
from pathlib import Path
import struct, sys, time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CPU0,WALL0=time.process_time(),time.monotonic()
kernel=ctypes.WinDLL('kernel32',use_last_error=True)
kernel.GetCurrentProcess.restype=wintypes.HANDLE
handle=kernel.GetCurrentProcess()
kernel.GetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
kernel.SetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.c_size_t]
pmask,smask=ctypes.c_size_t(),ctypes.c_size_t()
assert kernel.GetProcessAffinityMask(handle,ctypes.byref(pmask),ctypes.byref(smask))
affinity=1 << (pmask.value.bit_length()-1)
assert kernel.SetProcessAffinityMask(handle,affinity)
class Mem(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(x,ctypes.c_size_t) for x in ('peak_ws','ws','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
meminfo=ctypes.WinDLL('psapi').GetProcessMemoryInfo
meminfo.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD]
def guard():
    m=Mem();m.cb=ctypes.sizeof(m);assert meminfo(handle,ctypes.byref(m),m.cb)
    assert m.peak_ws < 1800*1024**2
    assert time.process_time()-CPU0<600
    return m.peak_ws
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,obj): (HERE/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def hashpeaks(p):
    return hashlib.sha256(b''.join(struct.pack('<dd',float(a),float(b)) for a,b in p)).hexdigest()
def counter(c): return {str(k):v for k,v in sorted(c.items(),key=lambda x:str(x[0]))}

def main():
    receipt=json.loads((HERE/'DOWNLOAD.json').read_text())
    path=HERE/'data'/receipt['file']
    assert sha(path)==receipt['sha256']
    levels=C.Counter();merges=C.Counter();joint=C.Counter();fields=C.Counter();instruments=C.Counter();adducts=C.Counter()
    trees={};features=C.defaultdict(set);smiles=set();keys=set();usi_counts=C.Counter();clean_usi=set();pseudo_usi=set()
    peakstats=C.Counter();exact=C.defaultdict(list);norm=C.defaultdict(list);pathstats=C.Counter();metadata=[]
    for idx,line in enumerate(path.open(encoding='utf-8'),1):
        if idx%100==0:guard()
        r=json.loads(line);n=int(r['ms_level']);merge=r.get('merge_type','MISSING')
        levels[n]+=1;merges[merge]+=1;joint[(n,merge)]+=1;fields.update(r.keys())
        instruments[r.get('instrument','MISSING')]+=1;adducts[(r.get('adduct'),r.get('polarity'))]+=1
        key=r.get('inchikey');keys.add(key);smiles.add(r.get('smiles'))
        tk=tuple(r.get(x) for x in ('dataset_id','feature_id','inchikey','adduct','polarity','charge'))
        features[(tk[0],tk[1])].add((key,tk[3],tk[4],tk[5]))
        t=trees.setdefault(tk,{'roots':[],'pseudo':[],'nodes':C.defaultdict(list),'invalid_paths':[]})
        clean=(n==2 and merge in ('MISSING','SINGLE_BEST_SCAN','SAME_ENERGY','ALL_ENERGIES'))
        pseudo=merge=='ALL_MSN_TO_PSEUDO_MS2'
        usis=r.get('usi',[]);usis=[usis] if isinstance(usis,str) else usis
        usi_counts.update(usis)
        if clean: clean_usi.update(usis);t['roots'].append((idx,float(r['precursor_mz'])))
        if pseudo:pseudo_usi.update(usis);t['pseudo'].append(idx)
        route=r.get('msn_precursor_mzs',[])
        valid=n>2 and isinstance(route,list) and len(route)==n-1 and all(isinstance(x,(float,int)) and math.isfinite(x) and x>0 for x in route)
        if n>2:
            if valid:t['nodes'][(n,tuple(route))].append(idx);pathstats['valid_rows']+=1
            else:t['invalid_paths'].append(idx);pathstats['invalid_rows']+=1
        peaks=r.get('peaks',[])
        assert all(isinstance(x,list) and len(x)==2 for x in peaks)
        peakstats['rows']+=1;peakstats['peaks']+=len(peaks)
        peakstats['num_peaks_mismatch_rows']+=len(peaks)!=r.get('num_peaks')
        validpeaks=all(math.isfinite(x) and math.isfinite(y) and x>0 and y>0 for x,y in peaks)
        peakstats['nonpositive_or_nonfinite_rows']+=not validpeaks
        rawhash=hashpeaks(peaks);exact[rawhash].append(idx)
        normhash=None
        if validpeaks and peaks:
            total=sum(y for x,y in peaks)
            normhash=hashpeaks(sorted((x,y/total) for x,y in peaks));norm[normhash].append(idx)
        metadata.append({k:v for k,v in r.items() if k!='peaks'}|{'row_1based':idx,'peaks_sha256':rawhash,'normalized_peaks_sha256':normhash,'clean_ms2':clean,'pseudo_ms2':pseudo,'valid_path':valid})
    out=HERE/'data'/'metadata.jsonl'
    with out.open('w',encoding='utf-8') as f:
        for r in metadata:f.write(json.dumps(r,separators=(',',':'))+'\n')
    linkstats=C.Counter();tree_rows=[];root_deltas=[];connected_keys=set()
    for tk,t in trees.items():
        present=set(t['nodes']);connected=set()
        for node in sorted(present):
            n,route=node
            if n==3:
                hasparent=bool(t['roots'])
                if hasparent:
                    connected.add(node)
                    root_deltas.append(min(abs(route[0]-mz) for _,mz in t['roots']))
            else:
                parent=(n-1,route[:-1]);hasparent=parent in present
                if parent in connected:connected.add(node)
            linkstats['nodes']+=1;linkstats['direct_parent_present_nodes']+=hasparent
            linkstats['missing_direct_parent_nodes']+=not hasparent
        linkstats['root_connected_nodes']+=len(connected)
        if connected:connected_keys.add(tk[2])
        tree_rows.append({'tree':list(tk),'root_rows':len(t['roots']),'pseudo_rows':len(t['pseudo']),'nodes':len(present),'root_connected_nodes':len(connected),'invalid_path_rows':len(t['invalid_paths']),'rows_per_node':counter(C.Counter(len(v) for v in t['nodes'].values()))})
    save('data/tree_census.json',tree_rows)
    from rdkit import Chem,RDLogger,__version__
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*')
    helper=ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/metric_key.py'
    sys.path.insert(0,str(helper.parent))
    from metric_key import metric_key,metric_smiles
    mapped=[];scaffolds=C.Counter();metric_keys=set();invalid=0
    for s in sorted(x for x in smiles if x):
        guard();ms=metric_smiles(s)
        if not ms:invalid+=1;continue
        m=Chem.MolFromSmiles(ms);mk=metric_key(ms);metric_keys.add(mk)
        sc=MurckoScaffold.MurckoScaffoldSmiles(mol=m,includeChirality=False)
        # Empty scaffold is one conservative block, not one independent block per identity.
        scaffolds[sc or '<ACYCLIC>']+=1
        mapped.append({'source_smiles':s,'metric_smiles':ms,'metric_key':mk,'murcko':sc or '<ACYCLIC>'})
    save('data/structure_mapping.json',mapped)
    summary={
        'scope':'one size-selected OTAVAPEP negative library; metadata/tree feasibility only',
        'rows':sum(levels.values()),'levels':counter(levels),'merge_types':counter(merges),'level_merge':counter(joint),
        'field_presence':counter(fields),'instruments':counter(instruments),'adduct_polarity':counter(adducts),
        'published_full_inchikeys':len(keys),'unique_smiles':len(smiles),'canonical_metric_keys':len(metric_keys),'invalid_smiles':invalid,
        'murcko_blocks':len(scaffolds),'structure_count_by_murcko':counter(scaffolds),
        'export_trees':len(trees),'feature_ids':len(features),'features_with_multiple_identity_or_ion_assignments':sum(len(v)>1 for v in features.values()),
        'trees_with_clean_ms2':sum(bool(t['roots']) for t in trees.values()),'trees_with_msn_nodes':sum(bool(t['nodes']) for t in trees.values()),
        'trees_with_clean_root_and_msn':sum(bool(t['roots']) and bool(t['nodes']) for t in trees.values()),
        'full_identities_with_root_connected_nodes':len(connected_keys),'path_rows':counter(pathstats),'links':counter(linkstats),
        'root_delta_Da_min_max': [min(root_deltas),max(root_deltas)] if root_deltas else None,
        'peak_integrity':counter(peakstats),'exact_peak_hash_groups_repeated':sum(len(v)>1 for v in exact.values()),
        'normalized_peak_hash_groups_repeated':sum(len(v)>1 for v in norm.values()),
        'unique_usis':len(usi_counts),'usis_reused_across_rows':sum(v>1 for v in usi_counts.values()),
        'clean_ms2_usis':len(clean_usi),'pseudo_usis':len(pseudo_usi),'clean_and_pseudo_shared_usis':len(clean_usi & pseudo_usi),
        'data_format_gate':bool(connected_keys),'training_authorized_by_result':False,'own_identification_gain':None,
        'metadata_sha256':sha(out),'tree_census_sha256':sha(HERE/'data/tree_census.json'),'structure_mapping_sha256':sha(HERE/'data/structure_mapping.json'),
        'input_sha256':receipt['sha256'],'protocol_sha256':sha(HERE/'CENSUS_PROTOCOL.txt'),'code_sha256':sha(__file__),
        'metric_helper_sha256':sha(helper),'rdkit':__version__,
        'resources':{'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,'peak_working_set_bytes':guard(),'cpu_affinity_mask':affinity,'gpu_hours':0,'cloud_usd':0},
        'limitations':['MSn nodes have route-level parents; exact scan parent unproven','OTAVAPEP negative only, not general natural-product diversity','MSnLib already partially exposed via public train; no unseen identity claim','No scores, models, B* comparison or target spectra examined']}
    save('summary.json',summary)
    print(json.dumps({k:summary[k] for k in ('rows','levels','canonical_metric_keys','murcko_blocks','export_trees','trees_with_clean_root_and_msn','links','data_format_gate','resources')}))

if __name__=='__main__':main()
