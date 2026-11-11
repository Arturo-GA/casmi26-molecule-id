"""Prepare a separate review candidate; never modify the submitted v1 payload."""
import hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
source=ROOT/'upload/census_runner.py';raw=source.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='85d48731b48f949367d9c1e46b8dfc0d003ba50e87ab276945f9d9abcefba805'
text=raw.decode()
text=text.replace('import pyarrow.parquet as pq','import pyarrow.parquet as pq\nfrom parent_parity import compare_parents',1)
start=text.index("    for i,old in enumerate(expected['parents']):")
end=text.index('    old_ids=',start)
text=text[:start]+"    parity=compare_parents(original,expected,max_per_parent=cfg.gen_max_per_parent)\n"+text[end:]
text=text.replace("historical_parent_records_verified=len(expected['parents']),historical_parity_pass=True,",
    "**parity,historical_parity_pass=True,",1)
text=text.replace("list_path=out/'r70_analogs.jsonl';summary_path=out/'r70_census.json'",
    "list_path=out/'r70_analogs.jsonl';summary_path=out/'r70_census.json'\n    attempts_path=out/'r70_parent_attempts.jsonl'\n    assert not attempts_path.exists()",1)
anchor="                result=census_query(analogs,target,library,cfg,derive.matching_transforms,expected_by_id[str(mid)],mask)"
assert text.count(anchor)==1
diagnostic="""                # Preserve all retrieved neighbors before historical parity assertions.
                attempt=dict(query_id=str(mid),query_index=qi,target_mass=target,
                  n_spectra_used=len(spectra),neighbors=[dict(rank=rank,sid=int(a[0]),
                    similarity=float(a[1]),shift=float(a[2]),is_np=bool(a[3]),
                    mass=float(library.struct_mass[int(a[0])]))
                    for rank,a in enumerate(analogs,1)])
                with attempts_path.open('a',encoding='utf-8') as attempts:
                    attempts.write(json.dumps(attempt,allow_nan=False)+'\\n');attempts.flush()
"""
text=text.replace(anchor,diagnostic+anchor,1)
text=text.replace("historical_parity_pass=complete,analogs=",
    "historical_parity_pass=complete,\n          historical_parity_contract='exact positions or explicit internal exact-score tie equivalence',\n          positional_exact_queries=sum(r['historical_positional_parity'] for r in records),\n          tie_equivalent_queries=sum(r['historical_tie_equivalence'] for r in records),\n          analogs=",1)
text=text.replace("rdkit=rdkit.__version__,python=sys.version,", "rdkit=rdkit.__version__,python=sys.version,numpy_version=np.__version__,",1)
text=text.replace("for p in (list_path,summary_path)","for p in (list_path,summary_path,attempts_path)",1)
text=text.replace("elapsed_seconds=report['elapsed_seconds'],runner_sha256=sha(__file__))",
    "elapsed_seconds=report['elapsed_seconds'],runner_sha256=sha(__file__),\n              positional_exact_queries=report['positional_exact_queries'],\n              tie_equivalent_queries=report['tie_equivalent_queries'],\n              historical_parity_contract=report['historical_parity_contract'])",1)
compile(text,'review_candidate_census_runner.py','exec')
(HERE/'census_runner.py').write_text(text,encoding='utf-8',newline='\n')
print(hashlib.sha256(text.encode()).hexdigest())
