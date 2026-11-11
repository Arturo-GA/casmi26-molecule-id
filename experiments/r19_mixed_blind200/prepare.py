"""Custodian: sample a mixed panel; print counts only, never query identities."""
from common import *
start=time.monotonic()
assert not (HERE/'sealed/confirmation_answers.json').exists(),'Never resample fixed confirmation'
available=read(HERE/'sealed/reservoir.json');survey=read(HERE/'survey.json')
assert sha(HERE/'sealed/reservoir.json')==survey['reservoir_sha256']
cat=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');props={m['key']:m for m in cat}
# Deterministic oversampling for quality checks, independent of answer retrieval.
rare=[r for r in available if r['rare']];common=[r for r in available if not r['rare']][:1600]
queue=rare+common;wanted=np.array(sorted({v['row'] for r in queue for v in r['views']}));raw={};offset=0
for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=8192,columns=RAW,use_threads=False):
    lo,hi=np.searchsorted(wanted,[offset,offset+len(batch)])
    if hi>lo:
        for row,rec in zip(wanted[lo:hi],batch.take(pa.array(wanted[lo:hi]-offset)).to_pylist()):raw[int(row)]=rec
    offset+=len(batch)
valid=[];rejections=collections.Counter()
for r in queue:
    views=[]
    for v in r['views']:
        x=np.array(raw[v['row']]['ms2_mzs']);y=np.array(raw[v['row']]['ms2_normalized_intensities'])
        if len(x)!=len(y):continue
        ok=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<v['prec']-1.5)&(y>0)
        if ok.sum()>=5:views.append(v)
    if views:valid.append(dict(r,views=views))
    else:rejections['no_usable_view']+=1
test=[];dev=[];used=set();testf=set();tests=set()
def pick(dest,eligible,limit,blocked_f=None,blocked_s=None):
    f={props[r['key']]['formula'] for r in dest};s={props[r['key']]['scaffold'] for r in dest}
    for _ in range(limit):
        pool=[r for r in valid if r['key'] not in used and eligible(r) and (blocked_f is None or props[r['key']]['formula'] not in blocked_f) and (blocked_s is None or props[r['key']]['scaffold'] not in blocked_s)]
        if not pool:break
        r=min(pool,key=lambda r:(props[r['key']]['formula'] in f,props[r['key']]['scaffold'] in s,h('sample:'+r['key'])))
        dest.append(r);used.add(r['key']);f.add(props[r['key']]['formula']);s.add(props[r['key']]['scaffold'])
def targets(r):return elements(props[r['key']]['formula'])&TARGET
for el,n in [('Se',1),('Si',4),('B',5),('I',25),('P',25)]:pick(test,lambda r,el=el:el in targets(r),n)
pick(test,lambda r:r['rare'],60-len(test))
test_rare=len(test);pick(test,lambda r:not r['rare'],200-len(test))
testf={props[r['key']]['formula'] for r in test};tests={props[r['key']]['scaffold'] for r in test}
for _ in range(5):
    for el in ('P','I','B','Si'):pick(dev,lambda r,el=el:el in targets(r),1,testf,tests)
pick(dev,lambda r:r['rare'],20-len(dev),testf,tests)
dev_rare=len(dev);pick(dev,lambda r:not r['rare'],100-len(dev),testf,tests)
assert len(test)==200 and len(dev)==100,(len(test),len(dev))
assert not testf&{props[r['key']]['formula'] for r in dev}
assert not tests&{props[r['key']]['scaffold'] for r in dev}
allrows=[dict(r,split='confirmation') for r in test]+[dict(r,split='development') for r in dev]
rng=np.random.default_rng(19101);allrows=[allrows[i] for i in rng.permutation(len(allrows))]
answers={'development':{},'confirmation':{}};queries=[];queryids=[];querypins={}
for i,r in enumerate(allrows,1):
    qid=f'M{i:03d}';queryids.append(qid);m=props[r['key']]
    for vi,v in enumerate(r['views'],1):queries.append(dict(molecule_id=qid,spectrum_id=f'{qid}_V{vi}',**raw[v['row']]))
    answers[r['split']][qid]=dict(key=r['key'],smiles=m['smiles'],formula=m['formula'],scaffold=m['scaffold'],source=r['source'],novelty=r['novelty'],rare=r['rare'],elements=sorted(targets(r)),rows=[v['row'] for v in r['views']])
out=HERE/'inputs';out.mkdir(exist_ok=True)
pq.write_table(pa.Table.from_pylist(queries),out/'queries.parquet')
for split,v in answers.items():save(HERE/f'sealed/{split}_answers.json',v)
save(out/'query_ids.json',queryids)
save(HERE/'development_ids.json',sorted(answers['development']))
save(HERE/'sealed/sampling_summary.json',dict(confirmation_rare=test_rare,development_rare=dev_rare,
    elements={split:{el:sum(el in r['elements'] for r in aa.values()) for el in sorted(TARGET)} for split,aa in answers.items()},
    novelty={split:dict(collections.Counter(r['novelty'] for r in aa.values())) for split,aa in answers.items()},
    unique_scaffolds={split:len({r['scaffold'] for r in aa.values()}) for split,aa in answers.items()}))
audit=dict(status='PASS',large_shuffle_population=len(available),quality_screened=len(queue),rejections=dict(rejections),queries=300,development=100,confirmation=200,
    spectra=len(queries),all_new_query_identities=True,between_development_confirmation_overlap={'identity':0,'formula':0,'scaffold':0},
    not_selected_using_retrieval_or_model_correctness=True,case_groups_hidden_from_rankers=True,seed=19101,
    hashes={str(p.relative_to(HERE)):sha(p) for p in [HERE/'PROTOCOL.txt',out/'queries.parquet',out/'query_ids.json',HERE/'development_ids.json',HERE/'sealed/development_answers.json',HERE/'sealed/confirmation_answers.json',HERE/'sealed/sampling_summary.json']},seconds=time.monotonic()-start)
save(HERE/'preparation_audit.json',audit);print(json.dumps(audit,ensure_ascii=False,indent=2))
