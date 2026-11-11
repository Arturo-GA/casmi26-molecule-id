"""Custodian selects and hides answers. Never prints per-case identity/group."""
from common import *
start=time.monotonic();assert not (HERE/'sealed/answer_key.json').exists()
cat,props,pool,old=eligible()
strict=[r for r in pool if r['novelty']=='strict' and r['post_R19_formula_new'] and r['post_R19_scaffold_new']]
diagnostic=[r for r in pool if elements(props[r['key']]['formula'])&{'B','Si'}]
queue=[r for r in strict if r['rare']]+sorted([r for r in strict if not r['rare']],key=lambda r:h('order:'+r['key']))[:1200]+diagnostic
queue=list({r['key']:r for r in queue}.values());wanted=np.array(sorted({v['row'] for r in queue for v in r['views']}));offset=0;raw={}
for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=8192,columns=RAW,use_threads=False):
    lo,hi=np.searchsorted(wanted,[offset,offset+len(batch)])
    if hi>lo:
        for row,rec in zip(wanted[lo:hi],batch.take(pa.array(wanted[lo:hi]-offset)).to_pylist()):raw[int(row)]=rec
    offset+=len(batch)
usable=[];reject=0
for r in queue:
    views=[]
    for v in r['views']:
        rec=raw[v['row']];x=np.array(rec['ms2_mzs']);y=np.array(rec['ms2_normalized_intensities'])
        if len(x)!=len(y):continue
        ok=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<float(rec['precursor_mz'])-1.5)&(y>0)
        if ok.sum()>=5:views.append(v)
    if views:usable.append(dict(r,views=views))
    else:reject+=1
selected=[];used=set();forms=set();scafs=set()
def isstrict(r):return r['novelty']=='strict' and r['post_R19_formula_new'] and r['post_R19_scaffold_new']
def pick(n,predicate):
    for _ in range(n):
        candidates=[r for r in usable if r['key'] not in used and predicate(r)]
        if not candidates:break
        r=min(candidates,key=lambda r:(props[r['key']]['formula'] in forms,props[r['key']]['scaffold'] in scafs,h('sample:'+r['key'])))
        selected.append(r);used.add(r['key']);forms.add(props[r['key']]['formula']);scafs.add(props[r['key']]['scaffold'])
for el,num in [('B',4),('Si',3),('Se',1),('I',18),('P',34)]:pick(num,lambda r,el=el:el in elements(props[r['key']]['formula']) and (el in {'B','Si'} or isstrict(r)))
pick(60-len(selected),lambda r:r['rare'] and isstrict(r));assert len(selected)==60
pick(140,lambda r:not r['rare'] and isstrict(r));assert len(selected)==200
selected=[selected[i] for i in np.random.default_rng(20101).permutation(200)]
answers={};queries=[]
for i,r in enumerate(selected,1):
    mid=f'X{i:03d}';m=props[r['key']]
    for j,v in enumerate(r['views'],1):queries.append(dict(molecule_id=mid,spectrum_id=f'{mid}_V{j}',**raw[v['row']]))
    answers[mid]=dict(key=r['key'],smiles=m['smiles'],formula=m['formula'],scaffold=m['scaffold'],source=r['source'],rare=r['rare'],elements=sorted(elements(m['formula'])&TARGET),novelty='strict' if isstrict(r) else 'diagnostic_new_identity',rows=[v['row'] for v in r['views']])
assert not {r['key'] for r in answers.values()}&{r['key'] for r in old.values()}
(HERE/'inputs').mkdir(exist_ok=True);pq.write_table(pa.Table.from_pylist(queries),HERE/'inputs/queries.parquet');save(HERE/'inputs/query_ids.json',list(answers));save(HERE/'sealed/answer_key.json',answers)
save(HERE/'sealed/sampling_summary.json',dict(elements={el:sum(el in r['elements'] for r in answers.values()) for el in sorted(TARGET)},novelty=dict(collections.Counter(r['novelty'] for r in answers.values())),sources=dict(collections.Counter(r['source'] for r in answers.values())),unique_formulas=len(forms),unique_scaffolds=len(scafs)))
report=dict(status='PASS',n=200,spectra=len(queries),screened=len(queue),no_usable_view_rejections=reject,new_identities_vs_all_prior_panels=True,R19_all300_excluded=True,selected_without_model_or_retrieval_correctness=True,labels_hidden=True,
    hashes={str(p.relative_to(HERE)):sha(p) for p in [HERE/'PROTOCOL.txt',HERE/'inputs/queries.parquet',HERE/'inputs/query_ids.json',HERE/'sealed/answer_key.json',HERE/'sealed/sampling_summary.json']},seconds=time.monotonic()-start)
save(HERE/'preparation_audit.json',report);print(json.dumps(report,indent=2))
