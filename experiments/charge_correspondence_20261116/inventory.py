"""CH01 metadata-only census of complementary ion-view coverage."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import hashlib,json,sys,time
from collections import defaultdict,Counter
from itertools import combinations
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/g0_novelty_20261116'))
from inventory_sources import windows_cpu_affinity,peak_working_set_bytes
import pyarrow as pa
import pyarrow.parquet as pq
START=time.monotonic();CPU=time.process_time()
AC=ROOT/'experiments/acquisition_ceiling_20261116'
MB=ROOT/'.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet'
SAFE={('[M+H]+','positive'),('[M+Na]+','positive'),('[M+K]+','positive'),('[M+NH4]+','positive'),('[M-H]-','negative'),('[M+Cl]-','negative')}
HPHM={('[M+H]+','positive'),('[M-H]-','negative')}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def known(value):return str(value or '').strip().casefold() not in {'','unknown','none','nan'}
def guard():
    if time.process_time()-CPU>600 or peak_working_set_bytes()>=2*1024**3:raise RuntimeError('CH01 resource limit')
def save(name,x):
    p=HERE/name;assert not p.exists(),str(p)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return p
def main():
    affinity=windows_cpu_affinity();pa.set_cpu_count(1);pa.set_io_thread_count(1)
    (HERE/'data').mkdir(exist_ok=True)
    all_pairs=json.loads((AC/'data/pairs.json').read_text(encoding='utf-8'))
    pairs=[p for p in all_pairs if p['formula_verified_equal']]
    assert len(pairs)==76
    rows=pq.read_table(AC/'data/reference_metadata.parquet',use_threads=False).to_pylist()
    grouped=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    excluded=Counter()
    for index,r in enumerate(rows):
        if r['query_source_record']:excluded['known_query_source_record']+=1;continue
        if r['energy_kind']!='single_eV' or not r['energy_eV']:excluded['not_explicit_single_eV']+=1;continue
        if not all(known(r[k]) for k in ['source','instrument','adduct']) or r['polarity'] not in ('positive','negative'):
            excluded['unknown_metadata']+=1;continue
        group=(r['corpus'],r['source'],r['instrument'],r['energy_eV'])
        grouped[group][r['key']][(r['adduct'],r['polarity'])].append(index)
    results=[];record_ids=set();source_interpretation=Counter()
    for p in pairs:
        guard();matches=[];views=defaultdict(list);institutional_views=defaultdict(list)
        for group,by_key in grouped.items():
            if p['true_key'] not in by_key or p['rival_key'] not in by_key:continue
            ions=sorted(set(by_key[p['true_key']])&set(by_key[p['rival_key']]))
            if len(ions)<2:continue
            view_pairs=[]
            for a,b in combinations(ions,2):
                inds=sorted({i for k in [p['true_key'],p['rival_key']] for ion in [a,b] for i in by_key[k][ion]})
                rr=[rows[i] for i in inds]
                safe=a in SAFE and b in SAFE
                entry=dict(views=[list(a),list(b)],conservative_monomer_forms=safe,
                    protonated_deprotonated={a,b}==HPHM,
                    record_count=len(inds),licenses=sorted({str(r['license']) for r in rr}),
                    all_licenses_explicit_by_or_bysa=all(r['license'] in ('CC BY','CC BY-SA') for r in rr),
                    distinct_record_ids=len({(r['corpus'],r['record_id']) for r in rr}),
                    metadata_row_indices=inds)
                view_pairs.append(entry)
                if safe:
                    vkey=(a,b,group[3]);token=dict(condition=list(group),**entry)
                    views[vkey].append(token)
                    if group[0]=='massbank_harmonized':
                        institutional_views[vkey].append(token)
                        record_ids.update(r['record_id'] for r in rr)
            matches.append(dict(condition=list(group),common_view_count=len(ions),view_pairs=view_pairs))
        coarse=[];institutional=[]
        for vkey,entries in views.items():
            if len({tuple(e['condition'][:2]) for e in entries})>=2:
                coarse.append(dict(views=[list(vkey[0]),list(vkey[1])],energy_eV=vkey[2],groups=entries))
        for vkey,entries in institutional_views.items():
            if len({e['condition'][1] for e in entries})>=2:
                institutional.append(dict(views=[list(vkey[0]),list(vkey[1])],energy_eV=vkey[2],groups=entries))
        results.append(dict(case_id=p['case_id'],cohort=p['cohort'],true_key=p['true_key'],rival_key=p['rival_key'],
            formula=p['formula'],same_nonempty_murcko_screen=p['same_nonempty_murcko_screen'],
            regioisomer_relation_certified=False,query_source=p['query_source'],
            query_multiple_ions=p['query_multiple_ions'],metadata_matches=matches,
            coarse_cross_source_designs=coarse,institutional_cross_source_designs=institutional))
    cols=['spectrum_id','name','smiles','inchikey','license','authors','publication','copyright']
    original=pq.read_table(MB,columns=cols,filters=[('spectrum_id','in',sorted(record_ids))],use_threads=False).to_pylist() if record_ids else []
    assert {r['spectrum_id'] for r in original}==record_ids
    names=defaultdict(set)
    record_to_key={r['record_id']:r['key'] for r in rows if r['corpus']=='massbank_harmonized'}
    for r in original:names[record_to_key[r['spectrum_id']]].add(str(r['name']))
    # Names are curator metadata for already fixed keys; no label discovery.
    named=[]
    for r in results:
        mb=[m for m in r['metadata_matches'] if m['condition'][0]=='massbank_harmonized' and any(v['conservative_monomer_forms'] for v in m['view_pairs'])]
        if mb:named.append(dict(case_id=r['case_id'],formula=r['formula'],same_nonempty_murcko_screen=r['same_nonempty_murcko_screen'],
            identities={k:sorted(names.get(k,set())) for k in [r['true_key'],r['rival_key']]},
            groups=[dict(condition=m['condition'],view_pairs=[{k:v for k,v in v.items() if k!='metadata_row_indices'}
                for v in m['view_pairs'] if v['conservative_monomer_forms']]) for m in mb]))
    def has(r,test):return any(test(v,m) for m in r['metadata_matches'] for v in m['view_pairs'])
    totals=dict(fixed_equal_formula_pairs=len(results),
        any_two_view_pairs=sum(bool(r['metadata_matches']) for r in results),
        conservative_monomer_view_pairs=sum(has(r,lambda v,m:v['conservative_monomer_forms']) for r in results),
        protonated_deprotonated_pairs=sum(has(r,lambda v,m:v['protonated_deprotonated']) for r in results),
        massbank_institution_known_pairs=len(named),
        coarse_cross_source_pairs=sum(bool(r['coarse_cross_source_designs']) for r in results),
        two_massbank_institutions_pairs=sum(bool(r['institutional_cross_source_designs']) for r in results))
    data=save('data/pair_inventory.json',results)
    save('data/source_identity_names.json',original)
    summary=dict(status='CENSUS_COMPLETE_NO_SPECTRA_SCORED',coverage=totals,
        named_massbank_candidates=named,
        institutional_cross_source_candidates=[{k:r[k] for k in ['case_id','formula','true_key','rival_key','institutional_cross_source_designs']}
            for r in results if r['institutional_cross_source_designs']],
        excluded_metadata_records=dict(excluded),input_metadata_records=len(rows),
        source_primary_identity_records_read=len(original),peak_arrays_read=False,new_labels_accessed=False,
        reserves_accessed=False,models_loaded=False,aliases_exhaustively_closed=False,
        protocol_sha256=sha(HERE/'PROTOCOL.txt'),code_sha256=sha(HERE/'inventory.py'),
        input_hashes={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in
            [AC/'data/pairs.json',AC/'data/reference_metadata.parquet',AC/'summary.json']},
        output_inventory_sha256=sha(data),
        resources=dict(cpu_seconds=time.process_time()-CPU,wall_seconds=time.monotonic()-START,
            peak_working_set_bytes=peak_working_set_bytes(),affinity=affinity,gpu_hours=0,rental_usd=0))
    guard();save('summary.json',summary)
    print(json.dumps({'coverage':totals,'resources':summary['resources'],'names':[{k:r[k] for k in ['case_id','identities']} for r in named]},ensure_ascii=False))
if __name__=='__main__':main()
