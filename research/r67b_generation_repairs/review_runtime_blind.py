"""R67B frozen-output aggregate audit; deliberately never loads answers/evaluation."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,statistics
from pathlib import Path
from collections import Counter,defaultdict

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
EXP=ROOT/'experiments/r67b_generation_repairs';OUT=EXP/'output'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
freeze=json.loads((EXP/'OUTPUT_FREEZE.json').read_text())
assert sha(OUT/'r67b_complete.json')==freeze['freeze_sha256']=='9e83da62d1c964efafa06e6f8f9c140a6c0a41e2a19dee4131fbb6fb9a8d7ec9'
for name,pin in freeze['files'].items():assert sha(OUT/name)==pin,name
records=[json.loads(s) for s in (OUT/'r67b_predictions.jsonl').read_text().splitlines()]
runtime=json.loads((OUT/'r67b_runtime_audit.json').read_text())
parity=json.loads((OUT/'r67b_parity.json').read_text())
complete=json.loads((OUT/'r67b_complete.json').read_text())
groups=defaultdict(dict)
for r in records:
    assert r['arm'] not in groups[r['query_id']]
    groups[r['query_id']][r['arm']]=r
assert len(records)==60 and len(groups)==20
def stats(v):return dict(min=min(v,default=0),median=statistics.median(v) if v else 0,max=max(v,default=0),sum=sum(v))
summary=dict(status='FROZEN_BLIND_RUNTIME_AUDIT',output_freeze_sha256=freeze['freeze_sha256'],queries=len(groups),rows=len(records),
             notebook_seconds=complete['seconds'],runtime_mask_status=runtime['status'],parity=parity,
             arms={},effects={},answers_read=False,evaluation_read=False,gpu=False,cpu_threads=1)
for mode in ('baseline_observer','mass_delta_only','reverse_order_only'):
    rows=[x[mode] for x in groups.values()];audits=[x['generation_audit'] for x in rows]
    parents=[p for a in audits for p in a['parents']]
    counters=Counter();origins=Counter();combos=Counter();accepted_combos=Counter();parent_ranks=Counter();mass_combos=Counter()
    for a in audits:
        assert a['audit_complete'] and not a.get('observer_errors')
        counters.update(a['counts'])
        for p in a['products']:
            origins[(p['origin'],p['status'])]+=1
            if p['status']=='accepted':accepted_combos[tuple(p['combo'])]+=1
            if p['status']=='rejected_mass':mass_combos[tuple(p['combo'])]+=1
        for p in a['parents']:
            for c in p['combo_paths_started']:combos[(c['origin'],tuple(c['combo']))]+=1
    for row in rows:
        amap={p['sid']:p['parent_rank'] for p in row['generation_audit']['parents']}
        for p in row['generated_proposals']:parent_ranks[amap[p['parent_sid']]]+=1
    summary['arms'][mode]=dict(
        queries=len(rows),skipped=sum(a.get('skipped',False) for a in audits),
        query_generated_counts=stats([len(r['generated_proposals']) for r in rows]),
        query_retrieved_counts=stats([len(r['recovered_candidates']) for r in rows]),
        queries_with_generated=sum(bool(r['generated_proposals']) for r in rows),
        queries_generated_top25=sum(any(p['origin']=='generated' for p in r['final_top25']) for r in rows),
        generated_top25_total=sum(sum(p['origin']=='generated' for p in r['final_top25']) for r in rows),
        parents_total=len(parents),parents_per_query=stats([len(a['parents']) for a in audits]),
        selected_parent_similarities=stats([p['similarity'] for p in parents]),
        raw_per_parent=stats([p['raw_returned'] for p in parents]),
        raw_unique_per_parent=stats([p.get('raw_unique_before_truncation',0) for p in parents]),
        matching_combos=stats([p.get('matching_combos',0) for p in parents]),
        applications_per_parent=stats([p['reaction_applications'] for p in parents]),
        parent_60_cap=sum(p['parent_output_cap_reached'] for p in parents),
        queries_with_parent_60_cap=sum(any(p['parent_output_cap_reached'] for p in a['parents']) for a in audits),
        parents_no_matching_combo=sum(p.get('matching_combos',0)==0 for p in parents),
        parents_matching_but_no_raw=sum(p.get('matching_combos',0)>0 and not p['raw_returned'] for p in parents),
        parents_with_raw=sum(bool(p['raw_returned']) for p in parents),
        truncation_60_brutal=sum(max(0,p.get('raw_unique_before_truncation',0)-p['raw_returned']) for p in parents),
        no_generated_query_diagnostics=[dict(query_id=r['query_id'],parents=len(r['generation_audit']['parents']),
                matching_combos=sum(p.get('matching_combos',0) for p in r['generation_audit']['parents']),
                raw_returned=r['generation_audit']['counts'].get('raw_returned',0),
                counts=r['generation_audit']['counts']) for r in rows if not r['generated_proposals']],
        parent_800_cap=sum(p['reaction_budget_exhausted'] for p in parents),
        query_150_cap=sum(a.get('accepted_total_cap_reached',False) for a in audits),
        counts=dict(counters),products_by_origin_status=[dict(origin=k[0],status=k[1],count=v) for k,v in sorted(origins.items())],
        started_combos=[dict(origin=k[0],combo=list(k[1]),count=v) for k,v in combos.most_common()],
        accepted_combos=[dict(combo=list(k),count=v) for k,v in accepted_combos.most_common()],
        rejected_mass_combos=[dict(combo=list(k),count=v) for k,v in mass_combos.most_common()],
        accepted_by_parent_rank=dict(parent_ranks),
        run_seconds=stats([r['seconds'] for r in rows]),
        generation_seconds=stats([a.get('seconds_including_observation',0) for a in audits]),
        libmax=stats([r['info'].get('lib_max',0) for r in rows]))
for mode in ('mass_delta_only','reverse_order_only'):
    details=[]
    for q,arms in groups.items():
        a,b=arms['baseline_observer'],arms[mode]
        gen_a={p['key'] for p in a['generated_proposals']};gen_b={p['key'] for p in b['generated_proposals']}
        ret_a={p['key'] for p in a['recovered_candidates']};ret_b={p['key'] for p in b['recovered_candidates']}
        top_a=[p['key'] for p in a['final_top25']];top_b=[p['key'] for p in b['final_top25']]
        par_a=[(p['sid'],p['parent_rank'],p['similarity']) for p in a['generation_audit']['parents']]
        par_b=[(p['sid'],p['parent_rank'],p['similarity']) for p in b['generation_audit']['parents']]
        assert ret_a==ret_b
        details.append(dict(query_id=q,generated_added=len(gen_b-gen_a),generated_lost=len(gen_a-gen_b),
                            generated_added_top25=len((gen_b-gen_a)&set(top_b)),
                            top25_added=len(set(top_b)-set(top_a)),top25_lost=len(set(top_a)-set(top_b)),
                            top25_order_changed=top_a!=top_b,top1_changed=top_a[:1]!=top_b[:1],
                            same_parent_sequence=par_a==par_b))
    summary['effects'][mode]=dict(queries_changed_generated=sum(bool(x['generated_added'] or x['generated_lost']) for x in details),
                                 **{k:sum(x[k] for x in details) for k in ['generated_added','generated_lost','generated_added_top25','top25_added','top25_lost','top25_order_changed','top1_changed']},
                                 all_same_parent_sequence=all(x['same_parent_sequence'] for x in details),by_query=details)
summary['runtime_counts']=dict(main_library=runtime.get('main_library'),external_library=runtime.get('external_library'),
                              analog_seed_checks=len(runtime['analog_seeds']['checks']),pool_windows=len(runtime['main_pool']['windows']),
                              pool_removed=sum(x['removed'] for x in runtime['main_pool']['windows']))
(HERE/'RUNTIME_REVIEW_COUNTS.json').write_text(json.dumps(summary,indent=2)+'\n')
compact={k:v for k,v in summary.items() if k not in ('arms','effects','parity')}
compact['arms']={m:{k:v for k,v in a.items() if k in ('parents_no_matching_combo','parents_matching_but_no_raw','parents_with_raw','truncation_60_brutal','queries_with_parent_60_cap','rejected_mass_combos','no_generated_query_diagnostics','products_by_origin_status')} for m,a in summary['arms'].items()}
compact['effects']={m:{k:v for k,v in a.items() if k!='by_query'} for m,a in summary['effects'].items()}
print(json.dumps(compact,indent=2))
