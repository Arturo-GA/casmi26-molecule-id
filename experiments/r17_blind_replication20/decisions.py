"""Manual phase A decisions plus an explicitly mechanical chemical-coverage tail."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def record(case_id,preferred,confidence,evidence,objections,signal,abstain=False):
    assert not (HERE/'freeze_A.json').exists(),'Phase A already frozen'
    cases=json.loads((HERE/'phase_A_cases.json').read_text(encoding='utf-8'));case=next(c for c in cases if c['case_id']==case_id)
    ids={c['candidate_id'] for c in case['candidates']};preferred=preferred.split();assert len(set(preferred))==len(preferred) and set(preferred)<=ids
    def chemical_score(c):
        e=c['chemical_evidence'];return sum(v['one_cut_intensity']+.6*v['two_cut_extra'] for v in e)/len(e)
    tail=sorted([c for c in case['candidates'] if c['candidate_id'] not in preferred],key=lambda c:(-chemical_score(c),c['candidate_id']))
    ranking=(preferred+[c['candidate_id'] for c in tail])[:25]
    path=HERE/'draft_A.json';rows=json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    assert case_id not in [r['case_id'] for r in rows],'Do not overwrite a reasoned decision silently'
    rows.append(dict(case_id=case_id,ranking=ranking,manually_ordered_prefix=preferred,confidence=confidence,evidence=evidence,objections=objections,research_signal=signal,
        would_abstain_from_exact_identity=abstain,tail_rule='After manually ordered prefix: mean(one-cut coverage + 0.6*two-cut extra), ties by randomized candidate_id. Not R13 scores.'))
    path.write_text(json.dumps(sorted(rows,key=lambda r:r['case_id']),indent=2,ensure_ascii=False),encoding='utf-8')
    print('Recorded blind phase A',case_id,'completed',len(rows),'/20')
