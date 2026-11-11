"""Freeze a phase after validation; never reads answers."""
import hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
phase=sys.argv[1];assert phase in ('A','B')
assert not (HERE/f'freeze_{phase}.json').exists(),'Already frozen'
rows=read(HERE/f'draft_{phase}.json');cases=read(HERE/'phase_A_cases.json')
assert len(rows)==20 and len({r['case_id'] for r in rows})==20
bycase={c['case_id']:c for c in cases};assert set(bycase)=={r['case_id'] for r in rows}
for r in rows:
    ids={m['candidate_id'] for m in bycase[r['case_id']]['candidates']};ranking=r['ranking']
    assert len(ranking)==min(25,len(ids)) and len(ranking)==len(set(ranking)) and set(ranking)<=ids
    assert r['confidence'] in ('alta','media','baja')
    assert r.get('evidence') or r.get('reason')
if phase=='B':
    f=read(HERE/'freeze_A.json');assert sha(HERE/'predictions_A.json')==f['predictions_sha256']
out=HERE/f'predictions_{phase}.json';out.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
audit=dict(phase=phase,utc=datetime.now(timezone.utc).isoformat(),predictions_sha256=sha(out),cases_sha256=sha(HERE/'phase_A_cases.json'),n=20,
    labels_opened=False,model_rankings_opened=phase=='B',ranking_validation='PASS',
    note='Manual chemical prefix; phase A remainder uses untrained fragment coverage. Procedural blinding, no memory isolation claim.')
(HERE/f'freeze_{phase}.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print(json.dumps(audit))
