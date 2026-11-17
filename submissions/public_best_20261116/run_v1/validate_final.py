"""Independent local output checks; no scoring labels or model execution."""
import csv
import datetime as dt
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=HERE/'final_audits'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
resources=limits.resource_limits();start=time.process_time()
from rdkit import Chem,rdBase,RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from collections import Counter
import pyarrow.parquet as pq
RDLogger.DisableLog('rdApp.*');assert rdBase.rdkitVersion=='2026.03.3'
def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
audit=read('base_final_audit.json');receipt=read('execution_receipt.json');v43=read('v43_execution_receipt.json')
assert audit['status']=='passed' and not audit['failures']
assert receipt['processed_molecules']==audit['processed_molecules']==400 and receipt['is_full_run']
assert audit['placeholder_rows']==v43['placeholder_rows']==0 and v43['main_errors']==0
assert all(s[2]=='ok' for s in audit['stages'])
assert all(x['all_neural_ok'] and x['rows']==10000 and x['molecules']==400 for x in audit['neural'].values())
assert audit['models']['public_sha256']!=audit['models']['second_sha256']
assert receipt['real_hidden_rerun'] is False and receipt['execution_mode']=='full_visible'
parity=json.loads((HERE.parent/'ready/code_parity_manifest.json').read_text());assert receipt['source_sha256']==parity['frozen_sha256']
submission=OUT/'submission.csv';actual_hash=limits.digest(submission);assert actual_hash==audit['submission_sha256']
with submission.open(encoding='utf-8',newline='') as f:
 reader=csv.DictReader(f);assert reader.fieldnames==['molecule_id','smiles'];rows=list(reader)
with (ROOT/'data/sample_submission.csv').open(encoding='utf-8',newline='') as f:sample=list(csv.DictReader(f))
expected=[r['molecule_id'] for r in sample];assert [r['molecule_id'] for r in rows]==expected
test=pq.read_table(ROOT/'data/test.parquet',columns=['molecule_id']).column(0).to_pylist()
assert len(rows)==len(set(expected))==400 and set(expected)==set(map(str,test))
canon=rdMolStandardize.TautomerEnumerator()
@lru_cache(maxsize=20000)
def identity(s):
 mol=Chem.MolFromSmiles(s);assert mol is not None
 elements=tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol()!='H').items()))
 Chem.RemoveStereochemistry(mol);key=Chem.MolToInchiKey(canon.Canonicalize(mol));assert key
 return key[:14],elements
duplicates_key=duplicates_composition=0;dummy=';'.join(['C'+'C'*i+'O' for i in range(25)])
for r in rows:
 assert time.process_time()-start<600
 values=r['smiles'].split(';');assert len(values)==25 and all(x.strip() for x in values) and r['smiles']!=dummy
 ids=[identity(s) for s in values]
 duplicates_key+=len({x[0] for x in ids})<25
 duplicates_composition+=len(set(ids))<25
result=dict(status='passed',checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(),rows=400,candidates_each=25,
 parsed_candidates=10000,unique_exact_smiles=identity.cache_info().currsize,placeholder_rows=0,
 duplicate_key14_rows=duplicates_key,duplicate_key14_composition_rows=duplicates_composition,
 rdkit_version=rdBase.rdkitVersion,submission_sha256=actual_hash,source_and_stage_receipts_verified=True,
 two_distinct_neural_models_confirmed_by_receipts=True,execution_mode='full_visible',own_hidden_score=None,
 cpu_seconds=time.process_time()-start,memory=limits.memory(),resource_limits=resources,
 limitations='Inference/output technical validation only; no generalization or historical-score equivalence claimed.')
(HERE/'FINAL_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
state=json.loads((HERE.parent/'RUN_STATUS.json').read_text());state.update(run_complete=True,all_stages_complete=True,
 final_output_validated=True,final_validation_evidence='run_v1/FINAL_VALIDATION.json',final_submission_sha256=actual_hash,
 final_output_rows=400,final_candidates_each=25,final_placeholder_rows=0)
(HERE.parent/'RUN_STATUS.json').write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result),flush=True)
