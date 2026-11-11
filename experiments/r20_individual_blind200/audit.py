"""Post-unblinding independent reconstruction of rankings, labels and raw acquisition."""
from common import *
from datetime import datetime,timezone
from ranking import load_arm,ordered,rank_scores
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key
start=time.monotonic();f=read(HERE/'final_freeze.json');ev=read(HERE/'unblind_event.json');e=read(HERE/'evaluation.json')
assert f['utc']<ev['utc']<e['utc']
for rel,digest in f['hashes'].items():assert sha(HERE/rel)==digest,rel
assert sha(HERE/'final_freeze.json')==ev['freeze_sha256']
pred=read(HERE/'predictions_frozen.json');auto=read(HERE/'automatic_rankings.json');ret=read(HERE/'retrieval.json');ex=read(HERE/'exact_scores.json')
cat=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');bysmi={c['smiles']:c for c in cat}
ds={mid:read(HERE/'dossiers'/f'{mid}.json') for mid in pred};ranks_checked=0;armchecks={}
for arm in ('original','expanded'):
    scores,armchecks[arm]=load_arm(arm,ret,ex)
    for mid,r in scores.items():
        idmap={c['smiles']:c['candidate_id'] for c in ds[mid]['candidates']};ss=r['smiles']
        values={f'R13_{seed}':r['neural'][j] for j,seed in enumerate((8601,8602,8603))}
        values.update(consensus=np.mean([1/(3+rank_scores(v)) for v in r['neural']],axis=0),coverage=r['coverage'],exact_blend=.9*r['coverage']+.1*r['exact'])
        for name,vs in values.items():
            assert auto[mid][arm+'_'+name]==[idmap[ss[j]] for j in ordered(ss,vs,mid)]
            ranks_checked+=1
metric_checks=0
for method,summary in e['metrics'].items():
    result=[]
    for r in e['cases']:
        mid=r['case_id'];props={c['candidate_id']:c for c in ds[mid]['candidates']}
        ranking=pred[mid]['ranking'] if method=='individual_mixed25' else pred[mid]['prefix'][:3] if method=='individual_prefix3' else auto[mid][method][:25]
        rank=next((i+1 for i,cid in enumerate(ranking) if bysmi[props[cid]['smiles']]['key']==r['key']),None)
        assert rank==r['methods'][method]['rank'];result.append(rank);metric_checks+=1
    assert summary['top1']==sum(x==1 for x in result)
    assert summary['top3']==sum(x is not None and x<=3 for x in result)
    assert abs(summary['mrr25']-sum(1/x if x else 0 for x in result)/200)<1e-12
for other,cmp in e['comparisons'].items():
    good=[r['case_id'] for r in e['cases'] if r['methods']['individual_mixed25']['top1'] and not r['methods'][other]['top1']]
    bad=[r['case_id'] for r in e['cases'] if not r['methods']['individual_mixed25']['top1'] and r['methods'][other]['top1']]
    assert good==cmp['corrected'] and bad==cmp['damaged'] and len(good)-len(bad)==cmp['net_top1']
for mid,r in ret.items():
    assert set(c['smiles'] for c in r['policies']['R0']['candidates'])<=set(c['smiles'] for c in r['policies']['R4']['candidates'])
answers=read(HERE/'sealed/answer_key.json');prior={**read(OLD/'sealed/development_answers.json'),**read(OLD/'sealed/confirmation_answers.json')}
assert len({a['key'] for a in answers.values()})==200
assert not {a['key'] for a in answers.values()}&{a['key'] for a in prior.values()}
# Recreate historical exclusions from the exact files pinned by R19, not a new recursive search including this experiment.
keys=set();formulas=set();scaffolds=set()
def walk(x,strict):
    if isinstance(x,list):
        for y in x:walk(y,strict)
    elif isinstance(x,dict):
        for fld in ('key','metric_key','inchikey14'):
            if isinstance(x.get(fld),str):keys.add(x[fld])
        if strict:
            if isinstance(x.get('formula'),str):formulas.add(x['formula'])
            if isinstance(x.get('scaffold'),str):scaffolds.add(x['scaffold'])
        for y in x.values():
            if isinstance(y,(list,dict)):walk(y,strict)
pins=read(OLD/'survey.json')['exclusion_pins']
for rel,digest in pins.items():
    p=ROOT/rel;assert sha(p)==digest,p
    strict=any(t in p.parts for t in ('r6_multiview_transfer_gpu','r13_molecular_families_local_gpu','r16_blind_expert20','r17_blind_replication20','r18_rare_elements_blind30'))
    walk(read(p),strict)
assert not {a['key'] for a in answers.values()}&keys
formulas|={a['formula'] for a in prior.values()};scaffolds|={a['scaffold'] for a in prior.values()}
strictcases=[a for a in answers.values() if a['novelty']=='strict'];diag=[a for a in answers.values() if a['novelty']!='strict']
assert len(strictcases)==193 and len(diag)==7
assert all(a['formula'] not in formulas and a['scaffold'] not in scaffolds for a in strictcases)
assert all(elements(a['formula'])&{'B','Si'} for a in diag)
assert sum(a['rare'] for a in answers.values())==60
assert all(a['rare']==bool(elements(a['formula'])&TARGET) for a in answers.values())
# Compare every acquisition column/array with the original public rows; preserve all public columns for the report.
queries=pq.read_table(HERE/'inputs/queries.parquet',use_threads=False).to_pylist();byview=collections.defaultdict(list)
for r in queries:byview[r['molecule_id']].append(r)
wanted={row:(mid,j) for mid,a in answers.items() for j,row in enumerate(a['rows'])};assert len(wanted)==481
indices=np.array(sorted(wanted));offset=0;rawchecks=0;public=collections.defaultdict(list)
for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=8192,use_threads=False):
    lo,hi=np.searchsorted(indices,[offset,offset+len(batch)])
    if hi>lo:
        for row,rec in zip(indices[lo:hi],batch.take(pa.array(indices[lo:hi]-offset)).to_pylist()):
            mid,j=wanted[int(row)];ans=answers[mid];q=byview[mid][j]
            assert rec['ingest_lib']==ans['source'] and rec['ingest_lib'] in SOURCES
            assert metric_key(rec['normalized_smiles'])==ans['key']
            for k in RAW:
                assert rec[k]==q[k]==ds[mid]['raw_views'][j][k],(mid,j,k)
            public[mid].append(dict(original_public_row=int(row),anonymous_view=j+1,values=rec));rawchecks+=1
    offset+=len(batch)
assert rawchecks==481
for mid,rows in public.items():rows.sort(key=lambda r:r['anonymous_view'])
save(HERE/'public_rows_post_unblind.json',dict(public))
for rel,digest in f['hashes'].items():assert sha(HERE/rel)==digest,rel
out=dict(status='PASS',utc=datetime.now(timezone.utc).isoformat(),frozen_artifact_checks=len(f['hashes']),ranking_recalculations=ranks_checked,
    case_metric_recalculations=metric_checks,raw_public_rows_all_acquisition_checks=rawchecks,raw_acquisition_fields=len(RAW),historical_exclusion_pin_checks=len(pins),
    identity_new_cases=200,strict_formula_scaffold_cases=193,identity_only_diagnostic_cases=7,group_labels_hidden_until_unblind=True,
    choices_and_rationales_unchanged=True,freeze_before_unblind=True,arms=armchecks,seconds=time.monotonic()-start)
save(HERE/'audit.json',out);print(json.dumps(out,indent=2))
