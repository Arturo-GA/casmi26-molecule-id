"""Custodian preparation: no identities or element-to-case mappings printed."""
import time
from common import *
start=time.monotonic();OUT=HERE/'reservoir';SEALED=HERE/'sealed'
assert not (SEALED/'answer_key.json').exists(),'Never replace a prepared panel'
mol,props,available,inputs,raw_counts,exkeys,exformula,exscaf=build_inventory()
# Validate actual peak arrays before selecting the panel. Metadata peak counts
# can include precursor/invalid peaks that the frozen encoder cannot consume.
allowed=['ms2_mzs','ms2_normalized_intensities','base_peak_intensity','adduct','ionization_mode','instrument_type','precursor_mz','collision_energy_orig','collision_energy_ev','collision_energy_orig_units']
rid=np.array(sorted({v['row'] for r in available for v in r['views']}));offset=0;raw={}
for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=8192,columns=allowed,use_threads=False):
    lo,hi=np.searchsorted(rid,[offset,offset+len(batch)])
    if hi>lo:
        for row,rec in zip(rid[lo:hi],batch.take(pa.array(rid[lo:hi]-offset)).to_pylist()):raw[int(row)]=rec
    offset+=len(batch)
mass_order=np.argsort([m['mass'] for m in mol],kind='stable');sorted_mass=np.array([m['mass'] for m in mol])[mass_order]
usable=[];rejected=collections.Counter()
for r in available:
    valid=[]
    for v in r['views']:
        row=raw[v['row']];x=np.array(row['ms2_mzs']);y=np.array(row['ms2_normalized_intensities'])
        if len(x)!=len(y):continue
        ok=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<row['precursor_mz']-1.5)&(y>0)
        if ok.sum()>=5:valid.append(v)
    if not valid:
        rejected['no_usable_spectrum']+=1;continue
    nm=float(np.median([v['neutral'] for v in valid]));lo,hi=np.searchsorted(sorted_mass,[nm*(1-1e-5),nm*(1+1e-5)])
    if not 2<=hi-lo<=40:
        rejected['candidate_pool_after_view_validation']+=1;continue
    usable.append(dict(r,views=valid,neutral=nm,cids=mass_order[lo:hi].tolist()))
save(HERE/'eligibility_validation.json',dict(status='PASS',raw_arrays_checked_before_selection=True,rejected_group_records=dict(rejected),
    counts={tier:{el:len({r['key'] for r in usable if r['novelty']==tier and el in r['target_elements']}) for el in TARGET} for tier in ('strict','new_formula','new_identity')},
    note='Earlier preparation stopped at a preflight assertion before writing answers or exposing case identities; no GPU or model inference was run. Invalid arrays are removed uniformly before selection.'))
available=usable
strict=[r for r in available if r['novelty']=='strict']
eligible_counts={el:len({r['key'] for r in strict if el in r['target_elements']}) for el in TARGET}
order_el=sorted(TARGET,key=lambda el:(eligible_counts[el],hashval('element'+el)))
selected=[];seen=set();used_f=set();used_s=set();source_n=collections.Counter()
def add(r,el):
    if r['key'] in seen:return False
    rr=dict(r,assigned_element=el);selected.append(rr);seen.add(r['key'])
    used_f.add(props[r['key']]['formula']);used_s.add(props[r['key']]['scaffold']);source_n[r['source']]+=1
    return True
# Predeclared single diagnostic fallback for elements with zero strict cases.
for el in order_el:
    if eligible_counts[el]:continue
    pool=[r for r in available if r['novelty']=='new_formula' and el in r['target_elements']]
    if pool:add(min(pool,key=lambda r:hashval(r['key']+r['source'])),el)
assert len(selected)<=1,'Survey-informed exception permits at most one diagnostic'
diagnostic_count=len(selected)
for round_index in range(30):
    progress=False
    for el in order_el:
        pool=[r for r in strict if r['key'] not in seen and el in r['target_elements']]
        if not pool:continue
        pool.sort(key=lambda r:(props[r['key']]['formula'] in used_f,props[r['key']]['scaffold'] in used_s,source_n[r['source']],hashval(r['key']+r['source'])))
        progress=add(pool[0],el) or progress
        if len(selected)==30:break
    if len(selected)==30 or not progress:break
assert len(selected)==30,{'selected':len(selected)}
assert sum(r['novelty']=='strict' for r in selected)==30-diagnostic_count
selected.sort(key=lambda r:hashval('order'+r['key']))
answers={};queries=[];pools={};catalogue={};reject=0
for r in selected:
    views=[]
    for v in r['views']:
        row=raw[v['row']];x=np.array(row['ms2_mzs']);y=np.array(row['ms2_normalized_intensities']);ok=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<row['precursor_mz']-1.5)&(y>0)
        if ok.sum()>=5:views.append((v,row))
    assert views,'Selected case lacks usable spectra; stop before interpretation, do not silently substitute'
    mid=f'Q{len(answers)+1:03d}'
    for vi,(v,row) in enumerate(views):queries.append(dict(molecule_id=mid,spectrum_id=mid+f'_V{vi+1}',**row))
    candidates=[mol[i] for i in r['cids']];pools[mid]=[m['smiles'] for m in candidates]
    for m in candidates:catalogue[m['smiles']]=dict(smiles=m['smiles'],formula=m['formula'],mass=m['mass'],key=m['key'])
    m=props[r['key']];answers[mid]=dict(key=r['key'],smiles=m['smiles'],formula=m['formula'],scaffold=m['scaffold'],source=r['source'],
        rows=[v['row'] for v,row in views],novelty=r['novelty'],target_elements=r['target_elements'],assigned_element=r['assigned_element'])
OUT.mkdir(exist_ok=True);SEALED.mkdir(exist_ok=True)
pq.write_table(pa.Table.from_pylist(queries),OUT/'queries.parquet');save(OUT/'candidate_pools.json',pools);save(OUT/'catalogue.json',catalogue);save(SEALED/'answer_key.json',answers)
audit=dict(status='PASS',queries=len(answers),spectra=len(queries),candidates=len(catalogue),selected_before_model_inference=True,
    no_forced_true_candidate=True,excluded_entire_R16_reservoir=125,excluded_entire_R17_reservoir=127,
    zero_identity_overlap=all(a['key'] not in exkeys for a in answers.values()),
    zero_formula_overlap=all(a['formula'] not in exformula for a in answers.values()),
    strict_scaffold_disjoint=sum(a['scaffold'] not in exscaf for a in answers.values()),
    novelty_counts=dict(collections.Counter(a['novelty'] for a in answers.values())),
    element_counts={el:sum(el in a['target_elements'] for a in answers.values()) for el in TARGET},
    source_counts=dict(collections.Counter(a['source'] for a in answers.values())),
    batch_unique_formulas=len({a['formula'] for a in answers.values()}),batch_unique_scaffolds=len({a['scaffold'] for a in answers.values()}),
    answer_key_sha256=sha(SEALED/'answer_key.json'),protocol_sha256=sha(HERE/'PROTOCOL.txt'),
    query_columns=allowed+['molecule_id','spectrum_id'],exclusion_inputs=inputs,seconds=time.monotonic()-start)
assert audit['zero_identity_overlap'] and audit['zero_formula_overlap'] and audit['strict_scaffold_disjoint']==30-diagnostic_count
save(HERE/'preparation_audit.json',audit);print(json.dumps({k:v for k,v in audit.items() if k!='exclusion_inputs'},ensure_ascii=False,indent=2))
