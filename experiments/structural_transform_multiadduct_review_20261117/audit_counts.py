"""TS03 aggregate and exclusion-token audit; no chemistry or raw spectra."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import collections as C
import hashlib,itertools,json,sys,time
from pathlib import Path
CPU0=time.process_time();HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SRC=ROOT/'experiments/structural_transform_multiadduct_20261117';DATA=SRC/'data'
FS=ROOT/'experiments/fragment_subgraph_signal_20261117';TS1=ROOT/'experiments/structural_transform_pairs_20261117'
META=ROOT/'experiments/allowed_roster_metadata_20261117/data/roster_metadata.jsonl'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT=1024**3;CONTROL=limits.resource_limits()
import numpy as np
CAP=0.
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,v):
    assert not p.exists();p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def guard():
    assert time.process_time()-CPU0<CAP
    return limits.memory()
def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        for line in f:guard();yield json.loads(line)
def draw(s,m):return int(hashlib.sha256(s.encode()).hexdigest(),16)%m
def main():
    global CAP
    s=load(SRC/'SUMMARY.json');f=load(SRC/'FREEZE.json')
    assert s['status'] in ('COMPLETE_GATE_PASS','COMPLETE_DATA_INSUFFICIENT') and s['chemical_unknown']==s['parent_unknown']==0
    assert s['worker_cpu_seconds']<f['worker_cpu_guard']+10 and s['new_external_export_cpu_seconds']<=300
    assert s['measured_phase_cpu_seconds']==s['worker_cpu_seconds']+s['new_external_export_cpu_seconds']
    bundle_summary=load(SRC/'BUNDLE_SUMMARY.json');assert bundle_summary['status']=='COMPLETE_BUNDLE_NO_MODEL_SCORES'
    CAP=min(100.,149.,1800-bundle_summary['measured_phase_cpu_seconds']-1.);assert CAP>1.
    assert sha(SRC/'FREEZE.json')==s['freeze_sha256'] and sha(SRC/'run.py')==f['code_sha256'] and sha(SRC/'PROTOCOL.txt')==f['protocol_sha256']
    assert f['tag']=='TS03' and f['phase_cpu_cap']==1800 and f['audit_cpu_reserved']==150
    assert f['worker_cpu_guard']==1800-s['new_external_export_cpu_seconds']-150-10
    assert sha(TS1/'census.py')==f['ts01_code_sha256'] and sha(ROOT/'tools/metric_key.py')==f['metric_helper_sha256']
    for name,h in s['outputs'].items():assert sha(DATA/name)==h
    exclusion_paths={'dev_truth.json':FS/'data/dev_truth.json','attempt02_chemistry':FS/'data/attempt02/chemical_cache.jsonl','attempt03_chemistry':FS/'data/attempt03/chemical_cache.jsonl','metadata':META}
    for name,p in exclusion_paths.items():assert sha(p)==f['source_hashes'][name]
    receipt=load(ROOT/'experiments/allowed_roster_metadata_20261117/OTHER_ADDUCT_SUMMARY.json')
    assert receipt['new_export_cpu_seconds']==s['new_external_export_cpu_seconds']==f['new_external_export_cpu_seconds']
    assert receipt['output_sha256']==s['spectra_source_sha256']==f['source_hashes']['spectra'] and receipt['rows']==61154
    bundle=DATA/'bundle';bm=load(bundle/'bundle_manifest.json')
    assert sha(bundle/'bundle_manifest.json')==bundle_summary['manifest_sha256'] and bm['source_gate_summary_sha256']==sha(SRC/'SUMMARY.json')
    assert bm['status']=='COMPLETE_NO_MODEL_SCORES' and not bm['structure_features'] and not bm['fitted_weights']
    assert sha(SRC/'BUNDLE_FREEZE.json')==bundle_summary['bundle_freeze_sha256']
    bf=load(SRC/'BUNDLE_FREEZE.json');assert sha(SRC/'build_bundle.py')==bf['code_sha256'] and sha(SRC/'BUNDLE_PROTOCOL.txt')==bf['protocol_sha256']
    assert set(bm['files'])=={'spectra.npz','identity_metadata.npz','train_labels.npz','eval_labels.npz'}
    for name,info in bm['files'].items():assert sha(bundle/name)==info['sha256'] and (bundle/name).stat().st_size==info['bytes']
    dev_receipt_path=ROOT/'experiments/allowed_roster_metadata_20261117/DEV_HASH_SUMMARY.json'
    dev_path=ROOT/'experiments/allowed_roster_metadata_20261117/data/dev_all_adduct_hashes.json'
    dr=load(dev_receipt_path);assert dr['status']=='COMPLETE_HASH_ONLY_EXCLUSION' and dr['identities']==301 and dr['views']==1452 and dr['invalid_views']==0
    assert sha(dev_path)==dr['output_sha256']=='0706a2e40bbdad2d81188859fb0d12023d764cc748d7907f2c137cf22d70585f'
    assert dr['cpu_seconds']==.734375 and bundle_summary['prior_measured_cpu_seconds']==s['measured_phase_cpu_seconds']+dr['cpu_seconds']
    assert bundle_summary['measured_phase_cpu_seconds']==bundle_summary['prior_measured_cpu_seconds']+bundle_summary['cpu_seconds_process']
    closure=load(SRC/'ALL_VIEW_DUPLICATE_CHECK.json');assert sha(SRC/'ALL_VIEW_DUPLICATE_CHECK.json')==bm['all_view_duplicate_check_sha256']
    assert closure['status']=='PASS_UNCHANGED_POPULATION_AND_PARTITION' and closure['matched_retained_identities']==0 and not closure['partition_changed']
    assert closure['census_summary_sha256']==sha(SRC/'SUMMARY.json') and closure['dev_hashes_sha256']==dr['output_sha256']
    pins={str(p.relative_to(ROOT)):sha(p) for p in [SRC/'SUMMARY.json',SRC/'FREEZE.json',*[DATA/n for n in s['outputs']],*exclusion_paths.values(),SRC/'BUNDLE_SUMMARY.json',SRC/'BUNDLE_FREEZE.json',SRC/'ALL_VIEW_DUPLICATE_CHECK.json',bundle/'bundle_manifest.json',*[bundle/n for n in bm['files']],dev_receipt_path,dev_path]}
    save(HERE/'FREEZE.json',{'before_private_values':True,'audit_sha256':sha(Path(__file__)),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'input_hashes':pins,'audit_cpu_cap_seconds':CAP})
    truth=load(exclusion_paths['dev_truth.json']);assert len(truth)==301
    tokens={v['key'] for v in truth.values()};scaffolds={v['scaffold'] for v in truth.values()};metric_tokens=set(tokens)
    for p in (exclusion_paths['attempt02_chemistry'],exclusion_paths['attempt03_chemistry']):
        for r in rows(p):
            if not r.get('pool_only') and r.get('key') in metric_tokens and r.get('raw'):tokens.add(r['raw'])
    chemicals={};accepted=C.defaultdict(list);denied=0
    for r in rows(DATA/'chemical_cache.jsonl'):
        raw=r['smiles'];assert raw not in chemicals and r.get('status')!='UNKNOWN'
        assert all(r.get(k) is not None for k in ('key','raw','scaffold'));chemicals[raw]=r
        reject=r['key'] in tokens or r['raw'] in tokens or r['scaffold'] in scaffolds;denied+=reject
        if not reject:accepted[r['key']].append(raw)
    assert len(chemicals)==s['raw_texts'] and denied==s['counts']['raw_excluded_dev_identity_alias_or_murcko']
    assert len(accepted)==s['counts']['identities_after_structure_exclusions']
    nodes=list(rows(DATA/'identities.jsonl'));parents=list(rows(DATA/'parents.jsonl'));N=len(nodes)
    assert N==s['retained_identities']==len(parents) and [n['index'] for n in nodes]==[p['index'] for p in parents]==list(range(N))
    keys=[n['key'] for n in nodes];assert keys==sorted(set(keys))
    rows_by_key=C.defaultdict(set);all_rows=set();metadata_raw=set();rowmeta={};source_adduct_counts=C.Counter()
    for r in rows(META):
        assert r['row'] not in all_rows;all_rows.add(r['row']);metadata_raw.add(r['normalized_smiles'])
        source_adduct_counts[r['adduct']]+=1
        code=json.dumps([str(r['instrument_type']).strip().casefold(),r['adduct'],sorted(float(v) for v in r['collision_energy_ev']),'ev'],separators=(',',':'))
        assert str(r['collision_energy_orig_units']).strip().casefold()=='ev'
        rowmeta[r['row']]=(r['adduct'],float(r['precursor_mz']),code)
        chem=chemicals[r['normalized_smiles']]
        if chem['key'] in accepted and r['normalized_smiles'] in accepted[chem['key']]:rows_by_key[chem['key']].add(r['row'])
    assert len(all_rows)==85154 and metadata_raw==set(chemicals)
    dev_hashes=load(dev_path);assert len(dev_hashes['exact'])==len(dev_hashes['l1'])==1452
    forbidden_spectra={'exact:'+h for h in dev_hashes['exact']}|{'l1:'+h for h in dev_hashes['l1']}
    seen_spectra=set();acq=[];cores=C.defaultdict(dict);dsu=list(range(N));registry={};row_identity={}
    def find(i):
        while dsu[i]!=i:dsu[i]=dsu[dsu[i]];i=dsu[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:dsu[max(a,b)]=min(a,b)
    def signature(kind,value,i):
        key=(kind,value)
        if key in registry:union(i,registry[key])
        else:registry[key]=i
    decompositions=0
    for i,(n,p) in enumerate(zip(nodes,parents)):
        guard();assert p['key']==n['key'] and p['status']==n['parent_status']=='COMPLETE'
        assert n['key'] in accepted and n['key'] not in tokens and n['scaffold'] not in scaffolds
        representative=min(accepted[n['key']],key=lambda raw:hashlib.sha256(('TS03|representative|'+raw).encode()).digest())
        assert n['smiles']==representative and chemicals[representative]['scaffold']==n['scaffold']
        sr=set(n['spectrum_rows']);assert len(sr)==len(n['spectrum_rows'])>0 and sr<=rows_by_key[n['key']] and not sr&seen_spectra;seen_spectra|=sr
        assert not forbidden_spectra.intersection(n['duplicate_hashes'])
        row_identity.update({row:i for row in sr})
        if not s['counts'].get('unusable_views',0):assert sr==rows_by_key[n['key']]
        signature('murcko',n['scaffold'] or 'ACYCLIC',i);signature('parent',p['parent'],i)
        for h in n['duplicate_hashes']:signature('duplicate',h,i)
        acq.append(set(n['acquisitions']));assert len(acq[-1])==len(n['acquisitions'])
        assert len({tuple(v) for v in p['decompositions']})==len(p['decompositions']);decompositions+=len(p['decompositions'])
        for core,var in p['decompositions']:
            signature('core',core,i);cores[core].setdefault(i,set()).add(var)
    assert len(seen_spectra)==s['retained_spectral_rows'] and decompositions==s['counts']['decompositions']
    components=C.defaultdict(list)
    for i in range(N):components[find(i)].append(i)
    for members in components.values():
        key=min(nodes[i]['key'] for i in members);split='heldout' if draw('TS03|split|'+key,5)==0 else 'train'
        for i in members:
            role='fit' if split=='train' else ('anchor' if draw('TS03|role|'+nodes[i]['key'],2)==0 else 'query')
            assert nodes[i]['component']==key and nodes[i]['split']==split and nodes[i]['role']==role
    assert len(components)==s['components'] and max(map(len,components.values()))==s['largest_component']
    positives=set();compatible=set();traincores=set();pair_adducts=C.defaultdict(set);train_pair_cores=C.defaultdict(set)
    core_numbers={core:i for i,core in enumerate(sorted(cores))}
    for core,bucket in cores.items():
        guard()
        for i,j in itertools.combinations(sorted(bucket),2):
            if not any(a!=b for a in bucket[i] for b in bucket[j]):continue
            positives.add((i,j));assert nodes[i]['component']==nodes[j]['component']
            if acq[i]&acq[j]:
                compatible.add((i,j))
                pair_adducts[(i,j)].update(json.loads(a)[1] for a in acq[i]&acq[j])
                if nodes[i]['split']=='train':traincores.add(core);train_pair_cores[(i,j)].add(core_numbers[core])
    for name,expected in (('positive_pairs.npy',positives),('compatible_positive_pairs.npy',compatible)):
        array=np.load(DATA/name,allow_pickle=False);assert array.shape==(len(expected),2) and {tuple(map(int,p)) for p in array}==expected
    assert len(positives)==s['positive_pairs_structural'] and len(compatible)==s['positive_pairs_acquisition_compatible']
    assert set(s['adduct_details'])==set(source_adduct_counts) and len(source_adduct_counts)==7
    retained_adducts=C.Counter(rowmeta[row][0] for row in seen_spectra)
    assert not s['counts'].get('unusable_views',0) and not s['counts'].get('identities_excluded_dev_spectral_duplicate',0)
    for adduct,detail in s['adduct_details'].items():
        members=[p for p,adducts in pair_adducts.items() if adduct in adducts]
        assert detail['source_views']==source_adduct_counts[adduct]
        assert detail['usable_views_before_duplicate_exclusion']==detail['eligible_views_before_duplicate_exclusion']==retained_adducts[adduct]
        assert detail['compatible_pairs']==len(members)
        assert detail['train_positive_pairs']==sum(nodes[i]['split']=='train' for i,j in members)
        assert detail['heldout_positive_pairs']==sum(nodes[i]['split']=='heldout' for i,j in members)
    trainpairs=sum(nodes[i]['split']=='train' for i,j in compatible)
    assert trainpairs==s['train_positive_pairs_compatible'] and len(compatible)-trainpairs==s['heldout_positive_pairs_compatible'] and len(traincores)==s['train_positive_core_port_signatures']
    anchors={i for i,n in enumerate(nodes) if n['role']=='anchor'};queries={i for i,n in enumerate(nodes) if n['role']=='query'}
    assert len(anchors)==s['heldout_anchor_identities'] and len(queries)==s['heldout_query_identities'] and not anchors&queries
    byacq=C.defaultdict(set);adj=C.defaultdict(set)
    for i in anchors:
        for a in acq[i]:byacq[a].add(i)
    for i,j in positives:adj[i].add(j);adj[j].add(i)
    observed={r['index']:r for r in load(DATA/'query_opportunities.json')};assert set(observed)==queries
    eligible=[];positivequeries=0;negativequeries=0
    for i in sorted(queries):
        guard();candidates=set().union(*(byacq[a] for a in acq[i]));pos=len(candidates&adj[i]);neg=len(candidates-adj[i]);ok=pos>0 and neg>=25
        assert observed[i]=={'index':i,'component':nodes[i]['component'],'positive_anchors':pos,'negative_anchors':neg,'eligible':ok}
        if ok:eligible.append(i)
        positivequeries+=pos>0;negativequeries+=neg>=25
    groups=len({nodes[i]['component'] for i in eligible})
    assert len(eligible)==s['eligible_heldout_queries'] and groups==s['eligible_heldout_components']
    assert positivequeries==s['heldout_queries_with_positive_anchor'] and negativequeries==s['heldout_queries_with_25_negative_anchors']
    gate=trainpairs>=300 and len(traincores)>=50 and len(eligible)>=100 and groups>=20;assert s['gate_pass']==gate
    assert gate and bm['identities']==N and bm['spectral_views']==len(seen_spectra) and bm['training_pairs']==trainpairs and bm['eligible_queries']==len(eligible)
    with np.load(bundle/'identity_metadata.npz',allow_pickle=False) as z:
        bc=z['component'];bs=z['split'];br=z['role'];bq=z['evaluation_queries']
    cn={c:i for i,c in enumerate(sorted({n['component'] for n in nodes}))}
    assert np.array_equal(bc,[cn[n['component']] for n in nodes]) and np.array_equal(bs,[int(n['split']=='heldout') for n in nodes])
    assert np.array_equal(br,[{'fit':0,'anchor':1,'query':2}[n['role']] for n in nodes]) and np.array_equal(bq,eligible)
    expected_train=sorted(train_pair_cores)
    with np.load(bundle/'train_labels.npz',allow_pickle=False) as z:
        bp=z['positive_pairs'];bpc=z['pair_component'];bo=z['core_offsets'];bi=z['core_ids']
    assert np.array_equal(bp,np.asarray(expected_train,np.int32)) and np.array_equal(bpc,bc[bp[:,0]])
    assert bo.shape==(len(bp)+1,) and bo[0]==0 and bo[-1]==len(bi) and (np.diff(bo)>0).all()
    for index,pair in enumerate(expected_train):assert bi[bo[index]:bo[index+1]].tolist()==sorted(train_pair_cores[pair])
    ordered_rows=sorted(seen_spectra);ordered_acq=sorted(set().union(*acq));ai={a:i for i,a in enumerate(ordered_acq)}
    assert bm['adduct_order']==sorted(source_adduct_counts);adduct_index={a:i for i,a in enumerate(bm['adduct_order'])}
    expected_meta=np.zeros((len(ordered_acq),15),np.float32)
    for index,code in enumerate(ordered_acq):
        inst,adduct,ce,unit=json.loads(code);assert unit=='ev'
        expected_meta[index,:min(4,len(ce))]=np.asarray(ce[:4])/100
        expected_meta[index,4:8]=[len(ce)/8,float(len(ce)>1),float(inst=='timstof'),float(inst!='timstof')]
        expected_meta[index,8+adduct_index[adduct]]=1
    with np.load(bundle/'spectra.npz',allow_pickle=False) as z:
        assert set(z.files)=={'mz','intensity','mask','precursor','identity','acquisition','adduct_id','acquisition_meta','retained_intensity_fraction','original_peak_count'}
        mz=z['mz'];intensity=z['intensity'];mask=z['mask'];fraction=z['retained_intensity_fraction'];count=z['original_peak_count']
        assert mz.shape==intensity.shape==mask.shape==(len(ordered_rows),96)
        assert np.isfinite(mz).all() and np.isfinite(intensity).all() and (intensity>=0).all()
        assert (mz[mask]>0).all() and (mask.sum(1)>0).all() and np.allclose(intensity.sum(1),1.,atol=1e-6)
        assert np.array_equal(mask.sum(1),np.minimum(count,96)) and np.allclose(intensity[~mask],0.) and np.allclose(mz[~mask],0.)
        assert ((fraction>0)&(fraction<=1.000001)).all()
        assert np.array_equal(z['identity'],[row_identity[row] for row in ordered_rows])
        assert np.array_equal(z['precursor'],[rowmeta[row][1] for row in ordered_rows])
        assert np.array_equal(z['acquisition'],[ai[rowmeta[row][2]] for row in ordered_rows])
        assert np.array_equal(z['adduct_id'],[adduct_index[rowmeta[row][0]] for row in ordered_rows])
        assert np.array_equal(z['acquisition_meta'],expected_meta)
        assert int((count>96).sum())==bundle_summary['views_top96_truncated']
        assert abs(float(fraction.mean())-bundle_summary['retained_fraction_mean'])<1e-7
        assert abs(float(fraction.min())-bundle_summary['retained_fraction_min'])<1e-7
    for rel,h in pins.items():guard();assert sha(ROOT/rel)==h
    mem=guard();cpu=time.process_time()-CPU0
    out={'status':'PASS_INDEPENDENT_CENSUS_AND_BUNDLE_AUDIT','decision':('GATE_PASS' if gate else 'DATA_INSUFFICIENT'),'raw_records':len(chemicals),'retained_identities':N,'retained_spectral_rows':len(seen_spectra),'excluded_raw_records':denied,'conservative_alias_scaffold_exclusions_verified':True,'cached_duplicate_core_parent_murcko_DSU_verified':True,'positive_pairs':len(positives),'compatible_pairs':len(compatible),'train_compatible_pairs':trainpairs,'train_core_signatures':len(traincores),'heldout_queries':len(queries),'eligible_heldout_queries':len(eligible),'eligible_components':groups,'gate_verified':True,'all_seven_adduct_counts_verified':True,'full1452view_exclusion_matches':0,'population_partition_unchanged':True,'bundle_mapping_normalization_and_train_labels_verified':True,'eval_labels_decoded':False,'top96_original_extraction_recomputed':False,'chemistry_calls':0,'original_peak_arrays_decoded':False,'development_used_for_exclusion_only':True,'development_scores_read':False,'prior_phase_cpu_seconds':bundle_summary['measured_phase_cpu_seconds'],'audit_cpu_seconds':cpu,'combined_with_finalization_reserve_seconds':bundle_summary['measured_phase_cpu_seconds']+cpu+1,'memory':mem,'gpu_used':False,'freeze_sha256':sha(HERE/'FREEZE.json')}
    save(HERE/'VALIDATION.json',out);print(json.dumps(out,allow_nan=False))
if __name__=='__main__':
    try:main()
    except Exception as e:
        print(json.dumps({'status':'AUDIT_STOPPED','error_type':type(e).__name__,'no_identifiers_printed':True}));raise SystemExit(1)
