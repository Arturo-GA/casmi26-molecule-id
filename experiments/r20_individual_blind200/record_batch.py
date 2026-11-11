"""Validate ASSISTANT-AUTHORED choices. Only the unreviewed ranking tail is automatic."""
from common import *
from datetime import datetime,timezone
src=Path(sys.argv[1]);rows=read(src);name=src.stem;out=HERE/'decisions'/f'{name}.json';assert not out.exists(),'Never overwrite a sealed batch'
assert not (HERE/'unblind_event.json').exists(),'Labels have been opened'
seen={r['case_id'] for p in (HERE/'decisions').glob('*.json') for r in read(p)['decisions']} if (HERE/'decisions').exists() else set()
inspections=[json.loads(x) for x in (HERE/'inspection_log.jsonl').read_text().splitlines()];auto=read(HERE/'automatic_rankings.json');items=[]
for r in rows:
    mid=r['case_id'];assert mid not in seen;seen.add(mid);c=read(HERE/'dossiers'/f'{mid}.json');allowed={m['candidate_id'] for m in c['candidates']};prefix=r['prefix']
    viewed=[x for x in inspections if x['case_id']==mid];assert viewed and all(x['dossier_sha256']==sha(HERE/'dossiers'/f'{mid}.json') for x in viewed)
    shown={cid for x in viewed for cid in x['shown_candidates']};assert set(prefix)<=shown
    assert len(prefix)==len(set(prefix)) and set(prefix)<=allowed and (len(prefix)>=min(2,len(allowed))) and len(prefix)<=5
    assert r['confidence'] in ('alta','media','baja') and isinstance(r['abstain'],bool)
    for field in ('evidence','contrast','model_use','limit'):assert isinstance(r[field],str) and len(r[field])>=20,(mid,field)
    tail=[]
    for cid in auto[mid]['original_consensus']+auto[mid]['expanded_consensus']:
        if cid not in prefix and cid not in tail:tail.append(cid)
    ranking=(prefix+tail)[:25]
    assert len(ranking)==min(25,len(allowed))
    items.append(dict(r,ranking=ranking,manual_prefix_length=len(prefix),tail_is_automatic=True,inspections=len(viewed),dossier_sha256=sha(HERE/'dossiers'/f'{mid}.json')))
save(out,dict(utc=datetime.now(timezone.utc).isoformat(),labels_opened=False,author='assistant_individual_review',source_sha256=sha(src),decisions=items))
state=read(HERE/'state.json');state.update(reviewed=len(seen),last_batch=name,updated_utc=datetime.now(timezone.utc).isoformat());save(HERE/'state.json',state)
print('SEALED',name,'cases',len(items),'total',len(seen),'/200')
