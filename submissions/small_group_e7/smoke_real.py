"""Small real-data run of the exact kernel plus unchanged-control checks."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import ast,json,time
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent
work=HERE/'smoke';work.mkdir(exist_ok=True)
data=ROOT/'experiments/modification_localization_expanded/results'
catalog=json.loads((data/'catalog.json').read_text());pairs=json.loads((data/'pair_manifest.json').read_text());raw=json.loads((data/'spectra.json').read_text())
selected=[p for p in pairs if p['panel']=='strict' and p['split']=='validation'][:8]
references={}
for p in pairs:
    rid=p['reference_row'];r=raw[str(rid)]
    references[rid]=dict(**r,inchikey14=p['reference'],normalized_smiles=catalog['references'][p['reference']]['smiles'],adduct=p['adduct'])
queries=[]
for p in selected:
    queries.append(dict(**raw[str(p['query_row'])],molecule_id='smoke_'+p['query'],adduct=p['adduct']))
pq.write_table(pa.Table.from_pylist(list(references.values())),work/'train.parquet')
pq.write_table(pa.Table.from_pylist(queries),work/'test.parquet')
pd.DataFrame(dict(molecule_id=[r['molecule_id'] for r in queries],smiles=['C']*len(queries))).to_csv(work/'sample_submission.csv',index=False)
os.environ['CASMI_DATA']=str(work);os.chdir(work)
import kernel
kernel.CFG.USE_COCONUT=False
start=time.monotonic();kernel.main()
sub=pd.read_csv(work/'submission.csv');control=pd.read_csv(work/'submission_control.csv')
kernel.validate_submission(sub,pd.read_csv(work/'sample_submission.csv'))
assert len(sub)==len(selected)
for a,b in zip(sub.smiles,control.smiles):assert a.split(';')[:5]==b.split(';')[:5]
# Every original numerical/helper function is bytecode-equivalent at AST level.
old_tree=ast.parse((ROOT/'submissions/control_snapshot/casmi26-analog-retrieval-cpu.py').read_text())
new_tree=ast.parse((HERE/'kernel.py').read_text())
old_nodes={n.name:n for n in old_tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
new_nodes={n.name:n for n in new_tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
for name,node in old_nodes.items():
    if name in ['main','ensure_rdkit','rank_query']:continue
    assert ast.dump(node)==ast.dump(new_nodes[name]),name
rank=new_nodes['rank_query']
rank.body=[n for n in rank.body if not (isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=="diag['_analogs']")]
assert ast.dump(rank)==ast.dump(old_nodes['rank_query'])
diag=pd.read_csv(work/'diagnostics.csv')
result=dict(status='PASS',real_queries=len(sub),reference_spectra=len(references),changed_rows=int((sub.smiles!=control.smiles).sum()),generated_total=int(diag.generated.sum()),inserted_total=int(diag.inserted.sum()),seconds=time.monotonic()-start,control_algorithm_ast_identical=True,protected_top5=True)
(HERE/'smoke_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
