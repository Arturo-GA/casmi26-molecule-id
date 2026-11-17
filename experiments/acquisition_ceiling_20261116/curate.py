"""AC01-C: metadata-only refinement of the four fixed MassBank pairs."""
import census as C
from collections import Counter, defaultdict
import json
import time
import pyarrow as pa
import pyarrow.parquet as pq

HERE=C.HERE
def known(x):
    return str(x or '').strip().casefold() not in ('','unknown','none','nan')
def strict_ce(m):
    c=m['condition']
    return all(known(x) for x in c) and c[4] in ('positive','negative')
def strict_ions(m):
    c=m['condition']
    ions=[x for x in m['shared_ions'] if known(x[0]) and x[1] in ('positive','negative')]
    return all(known(x) for x in c[:3]) and len(ions)>=2
def guard():
    if time.process_time()-C.CPU_START>60:raise TimeoutError('curation CPU budget')
    C.guard()
def main():
    assert not (HERE/'curation_summary.json').exists()
    affinity=C.windows_cpu_affinity();pa.set_cpu_count(1);pa.set_io_thread_count(1)
    pairs=C.read_json('experiments/acquisition_ceiling_20261116/data/pairs.json')
    equal=[p for p in pairs if p['formula_verified_equal']]
    selected=[p for p in equal if any(strict_ce(m) and m['condition'][0]=='massbank_harmonized'
        for m in p['reference_ce3_record_disjoint_matches'])]
    assert len(selected)==4
    selected_keys={p[k] for p in selected for k in ('true_key','rival_key')}
    table=pq.read_table(C.path('experiments/acquisition_ceiling_20261116/data/reference_metadata.parquet'))
    rows=[r for r in table.to_pylist() if r['key'] in selected_keys and r['corpus']=='massbank_harmonized']
    by_source_row={r['source_row']:r for r in rows}
    assert len(by_source_row)==len(rows)
    info=defaultdict(lambda:dict(names=set(),smiles=set()))
    offset=0
    for batch in pq.ParquetFile(C.path(C.MB_REL)).iter_batches(batch_size=8192,
            columns=['name','smiles','spectrum_id'],use_threads=False):
        idx=sorted(i-offset for i in by_source_row if offset<=i<offset+batch.num_rows)
        if idx:
            sub=batch.take(pa.array(idx,type=pa.int32())).to_pylist()
            for i,r in zip(idx,sub):
                ref=by_source_row[offset+i]
                assert str(r['spectrum_id'])==ref['record_id']
                assert C.metric_key(r['smiles'])==ref['key']
                info[ref['key']]['names'].add(str(r['name']))
                info[ref['key']]['smiles'].add(str(r['smiles']))
        offset+=batch.num_rows;guard()
    cases=[]
    for p in selected:
        matches=[m for m in p['reference_ce3_record_disjoint_matches']
            if strict_ce(m) and m['condition'][0]=='massbank_harmonized']
        evidence=[]
        for match in matches:
            cond=match['condition'];keys=[p['true_key'],p['rival_key']]
            rr=[r for r in rows if r['key'] in keys and not r['query_source_record'] and
                [r['corpus'],r['source'],r['instrument'],r['adduct'],r['polarity']]==cond and
                r['energy_kind']=='single_eV' and r['energy_eV'] in match['common_simple_eV']]
            counts={k:{str(e):len({r['record_id'] for r in rr if r['key']==k and r['energy_eV']==e})
                for e in match['common_simple_eV']} for k in keys}
            assert all(n>0 for v in counts.values() for n in v.values())
            evidence.append(dict(**match,distinct_record_ids_by_key_energy=counts,
                licenses=sorted({r['license'] for r in rr}),
                original_record_ids_unique=len({r['record_id'] for r in rr})==len(rr)))
        cases.append(dict(case_id=p['case_id'],formula=p['formula'],true_key=p['true_key'],rival_key=p['rival_key'],
            public_names={k:sorted(info[k]['names']) for k in [p['true_key'],p['rival_key']]},
            same_nonempty_murcko_screen=p['same_nonempty_murcko_screen'],
            regioisomer_relation_certified=False,query_source=p['query_source'],
            query_simple_energy_groups=p['query_simple_energy_groups'],
            query_reference_ce3_same_metadata=p['query_reference_ce3_same_metadata'],
            institutional_reference_groups=evidence,
            institutions_with_common_ce3=sorted({m['condition'][1] for m in matches}),
            cross_institution_ceiling_candidate=len({m['condition'][1] for m in matches})>=2,
            independent_acquisitions_certified=False))
    summary=dict(status='metadata_only_curation_no_observability_test',
        equal_formula_pairs=len(equal),
        strict_ce3_pairs=sum(any(strict_ce(m) for m in p['reference_ce3_record_disjoint_matches']) for p in equal),
        strict_multi_ion_pairs=sum(any(strict_ions(m) for m in p['cross_ion_record_disjoint_matches']) for p in equal),
        strict_protonated_deprotonated_pairs=sum(any(strict_ions(m) and m['protonated_deprotonated']
            for m in p['cross_ion_record_disjoint_matches']) for p in equal),
        institution_known_massbank_ce3_pairs=len(cases),
        multiple_institutions_ce3_pairs=sum(c['cross_institution_ceiling_candidate'] for c in cases),
        cases=cases,limits=['No peak arrays read','Record IDs do not establish experimental independence',
            'Public names and same scaffold are curation cues, not certified regioisomerism',
            'Source aggregates from train may pool distinct runs or copied records',
            'No independent query/reference comparison has been performed'],
        source_pins={str(p.relative_to(C.ROOT)).replace('\\','/'):C.digest(p) for p in
            [HERE/'CURATION_PROTOCOL.txt',HERE/'curate.py',HERE/'summary.json',HERE/'data/pairs.json',HERE/'data/reference_metadata.parquet']},
        resources=dict(cpu_seconds=time.process_time()-C.CPU_START,wall_seconds=time.monotonic()-C.START,
            peak_working_set_bytes=C.peak_working_set_bytes(),affinity=affinity,gpu_hours=0,rental_usd=0))
    guard()
    (HERE/'curation_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    detail={k:{f:sorted(v) for f,v in d.items()} for k,d in info.items()}
    (HERE/'data/curation_structures.json').write_text(json.dumps(detail,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('cases','source_pins')},ensure_ascii=False))
    for c in cases:print(json.dumps({k:c[k] for k in ('case_id','public_names','institutions_with_common_ce3')},ensure_ascii=False))
if __name__=='__main__':main()
