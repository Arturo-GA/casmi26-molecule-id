"""Final integrity closure. Does not deserialize answers or sampling labels."""
from common import *
from datetime import datetime, timezone

assert not (HERE/'final_freeze.json').exists()
assert not (HERE/'unblind_event.json').exists()
state=read(HERE/'state.json')
assert state['reviewed']==200 and not state['answers_opened']
verified={}
for manifest in ('support_freeze.json','dossier_manifest.json','preparation_audit.json'):
    for rel,digest in read(HERE/manifest)['hashes'].items():
        assert sha(HERE/rel)==digest,(manifest,rel)
        verified[rel]=digest
ids=read(HERE/'inputs/query_ids.json');assert ids==[f'X{i:03d}' for i in range(1,201)]
inspections=[json.loads(s) for s in (HERE/'inspection_log.jsonl').read_text().splitlines()]
automatic=read(HERE/'automatic_rankings.json');decisions={};batches=[];rationale_texts=set()
for p in sorted((HERE/'decisions').glob('manual_batch_*.json')):
    batch=read(p);src=HERE/p.name;original=read(src)
    assert sha(src)==batch['source_sha256'] and batch['labels_opened'] is False
    assert batch['author']=='assistant_individual_review'
    assert len(original)==len(batch['decisions'])==10
    for authored,r in zip(original,batch['decisions']):
        assert all(r[k]==v for k,v in authored.items())
        mid=r['case_id'];assert mid not in decisions
        dossier=read(HERE/'dossiers'/f'{mid}.json');allowed={c['candidate_id'] for c in dossier['candidates']}
        history=[x for x in inspections if x['case_id']==mid and x['utc']<=batch['utc']]
        assert history and len(history)==r['inspections']
        assert all(x['dossier_sha256']==r['dossier_sha256']==sha(HERE/'dossiers'/f'{mid}.json') for x in history)
        viewed={c for x in history for c in x['shown_candidates']}
        prefix=r['prefix'];assert set(prefix)<=viewed<=allowed
        assert len(set(prefix))==len(prefix)==r['manual_prefix_length']
        assert min(2,len(allowed))<=len(prefix)<=5
        assert r['confidence'] in ('alta','media','baja') and isinstance(r['abstain'],bool)
        for k in ('evidence','contrast','model_use','limit'):
            assert isinstance(r[k],str) and len(r[k])>=20
        assert r['evidence'] not in rationale_texts;rationale_texts.add(r['evidence'])
        tail=[]
        for c in automatic[mid]['original_consensus']+automatic[mid]['expanded_consensus']:
            if c not in prefix and c not in tail:tail.append(c)
        assert r['ranking']==(prefix+tail)[:25] and len(r['ranking'])==min(25,len(allowed))
        decisions[mid]=dict(r,batch=p.name,sealed_utc=batch['utc'],shown_candidate_count=len(viewed))
    batches.append(dict(path=str(p.relative_to(HERE)),sha256=sha(p),utc=batch['utc'],source_sha256=sha(src)))
    verified[str(p.relative_to(HERE))]=sha(p);verified[p.name]=sha(src)
assert len(batches)==20 and set(decisions)==set(ids)
save(HERE/'predictions_frozen.json',{mid:decisions[mid] for mid in ids})
for rel in ('support_freeze.json','inspection_log.jsonl','predictions_frozen.json','finalize.py','evaluate.py','retrieval_choice.json','../r6_multiview_transfer_gpu/upload/molecules.json','../../tools/metric_key.py'):
    verified[rel]=sha(HERE/rel)
now=datetime.now(timezone.utc).isoformat()
freeze=dict(status='FROZEN_ALL_200_BEFORE_ANSWERS',utc=now,labels_opened=False,cases=200,manual_top1_and_prefix=True,automatic_tail_explicit=True,
    author='assistant_individual_review',hashes=verified,batches=batches,inspection_events=len(inspections),
    checks=['all200 individually inspected before their batch seal','200 unique evidence texts; manual source matches sealed decision',
        'manual candidates actually shown before seal','all dossier/model/input/answer-file hashes intact','automatic tail matches preregistered policy'],
    limitation='Procedural blinding within one assistant workspace; not an externally isolated study.')
save(HERE/'final_freeze.json',freeze)
state.update(status='SEALED_READY_TO_EVALUATE',updated_utc=now,final_freeze_sha256=sha(HERE/'final_freeze.json'));save(HERE/'state.json',state)
print(json.dumps(dict(status=freeze['status'],cases=200,verified_files=len(verified),utc=now,final_freeze_sha256=sha(HERE/'final_freeze.json'),answers_opened=False),indent=2))
