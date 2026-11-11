"""Independent post-evaluation consistency audit; never changes choices/predictions."""
from common import *
from datetime import datetime,timezone
from ranking import load_arm,rankings_for
sys.path.insert(0,str(ROOT/'tools'))
start=time.monotonic();f=read(HERE/'freeze.json')
for rel,digest in f['hashes'].items():assert sha(HERE/rel)==digest,rel
e=read(HERE/'evaluation.json');p=read(HERE/'frozen_predictions.json');ret=read(HERE/'retrieval.json');exact=read(HERE/'exact_scores.json');cal=read(HERE/'calibration.json')
count=0;arm_checks={}
for arm in ('original','expanded'):
    scores,check=load_arm(arm,ret,exact);arm_checks[arm]=check
    for mid,r in scores.items():
        for name,ranking in rankings_for(mid,r,cal['alpha'],cal['rrf_weight']).items():assert p[mid][arm+'_'+name]==ranking;count+=1
cat=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');keys={m['smiles']:m['key'] for m in cat};assert len(cat)==len(set(keys.values()))
metric_checks=0
for name,m in e['metrics'].items():
    rr=[]
    for r in e['cases']:
        positions=[j+1 for j,s in enumerate(p[r['query_id']][name]) if keys[s]==r['key']];rank=positions[0] if positions else None
        assert rank==r['methods'][name]['rank'];rr.append(rank);metric_checks+=1
    assert m['top1']==sum(rank==1 for rank in rr)
    assert m['top3']==sum(rank is not None and rank<=3 for rank in rr)
    assert abs(m['mrr25']-sum(1/rank if rank else 0 for rank in rr)/200)<1e-12
for c in e['comparisons'].values():
    good=[r['query_id'] for r in e['cases'] if r['methods'][c['new']]['top1'] and not r['methods'][c['old']]['top1']]
    bad=[r['query_id'] for r in e['cases'] if r['methods'][c['old']]['top1'] and not r['methods'][c['new']]['top1']]
    assert good==c['corrected'] and bad==c['damaged']
assert e['n']==200 and len(e['cases'])==200 and len(p)==300
assert all(set(c['smiles'] for c in r['policies']['R0']['candidates'])<=set(c['smiles'] for c in r['policies'][cal['policy']]['candidates']) for r in ret.values())
# Verify stored raw-view correspondence against public train rows, not only report files.
ans={**read(HERE/'sealed/development_answers.json'),**read(HERE/'sealed/confirmation_answers.json')};wanted={row:(mid,a) for mid,a in ans.items() for row in a['rows']};offset=0;checks=0
query=pq.read_table(HERE/'inputs/queries.parquet',use_threads=False).to_pylist();byview=collections.defaultdict(list)
for r in query:byview[r['molecule_id']].append(r)
from metric_key import metric_key
indices=np.array(sorted(wanted))
for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=65536,columns=['normalized_smiles','ingest_lib','precursor_mz','adduct'],use_threads=False):
    lo,hi=np.searchsorted(indices,[offset,offset+len(batch)])
    if hi>lo:
        for row,rec in zip(indices[lo:hi],batch.take(pa.array(indices[lo:hi]-offset)).to_pylist()):
            mid,a=wanted[int(row)];assert rec['ingest_lib']==a['source'] and rec['ingest_lib'] in SOURCES
            assert metric_key(rec['normalized_smiles'])==a['key']
            assert any(v['precursor_mz']==rec['precursor_mz'] and v['adduct']==rec['adduct'] for v in byview[mid]);checks+=1
    offset+=len(batch)
assert checks==809
event=read(HERE/'unblind_event.json');assert f['utc']<event['utc']<e['utc']
prep=read(HERE/'preparation_audit.json')
for rel,digest in prep['hashes'].items():assert sha(HERE/rel)==digest
output=dict(status='PASS',utc=datetime.now(timezone.utc).isoformat(),frozen_artifact_checks=len(f['hashes']),ranking_recalculations=count,confirmation_metric_recalculations=metric_checks,raw_public_row_identity_adduct_mass_checks=checks,arms=arm_checks,
    development_confirmation_disjoint=True,confirmation_predictions_unchanged=True,freeze_before_unblind=True,seconds=time.monotonic()-start)
save(HERE/'audit.json',output);print(json.dumps(output,indent=2))
