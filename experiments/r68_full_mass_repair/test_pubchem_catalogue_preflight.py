"""End-to-end CPU diagnostic on invented windows; no real panel or answers."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m
diag=load('test_diag',HERE/'pubchem_catalogue_preflight.py')
old=HERE/'revisions/v2/upload'
metric=load('metric_key',old/'metric_key.py')
chem_path=ROOT/'research/r67_class3_generation_audit/public_source/casmi26-v3-models/code/casmi/chem.py'
chem=load('test_public_chem',chem_path)
class Mask:
    def forbidden(self,s):
        key=metric.metric_key(s)
        assert key,diag.UNKEYABLE
        return s=='CCO'
mask=Mask()
assert not diag.inspect_candidate('CCC',mask,chem,metric)['anomaly']
assert diag.inspect_candidate('*',mask,chem,metric)['reason']=='inchi_key_unavailable'
assert diag.inspect_candidate('C(C)(C)(C)(C)C',mask,chem,metric)['reason']=='smiles_parse_or_sanitize_failure'
byte=diag.inspect_candidate(b'CCC',mask,chem,metric)
assert byte['possible_adapter_coercion_failure'] and not byte['public_parser_would_reject']
assert byte['adapter_str_parser_reject'] and byte['decoded_parser_reject'] is False

fixture=HERE/'checks'/('catalogue_diagnostic_fixture_'+str(os.getpid()))
fixture.mkdir(exist_ok=False)
payload=fixture/'payload';payload.mkdir();inputs=fixture/'input';inputs.mkdir();out=fixture/'output'
for name in ('component_mask.py','metric_key.py','public_0480.ipynb'):shutil.copyfile(old/name,payload/name)
key=metric.metric_key('CCO')
spec=dict(query_count=20,withdrawn_count=12,allow_legitimate_generated_targets=True,
 query_to_identity_mapping_included=False,blocked_group_tokens=['synthetic-group'],
 forbidden_metric_keys=[key],forbidden_raw_keys=[],forbidden_smiles_sha256=[])
(payload/'reference_mask.json').write_text(json.dumps(spec))
pq.write_table(pa.Table.from_pylist([dict(normalized_smiles='CCO',group_token='synthetic-group',metric_key=key)]),
 payload/'reference_identity_lookup.parquet')
pq.write_table(pa.Table.from_pylist([dict(molecule_id='synthetic-'+str(i),adduct='[M+H]+',
 precursor_mz=chem.precursor_mz_from_mass(100.,'[M+H]+')) for i in range(20)]),payload/'queries.parquet')
manifest=dict(experiment='R68_FULL_MASS_REPAIR',n_queries=20,
 files={p.name:diag.sha(p) for p in payload.iterdir()})
(payload/'launch_manifest.json').write_text(json.dumps(manifest))
source=inputs/'casmi26-v3-models/code/casmi';source.mkdir(parents=True);shutil.copyfile(chem_path,source/'chem.py')
prior=inputs/'prior';prior.mkdir();tier=prior/'casmi26-pubchem-tier';tier.mkdir()
for name,path,smiles in [('pc',tier,['CCC','CCO','*','C(C)(C)(C)(C)C']),('delta_pc',prior,['CCCC']),('growth_pc',prior,['CCN'])]:
    encoded=[s.encode('ascii') for s in smiles];n=len(smiles)
    np.save(path/(name+'_mass.npy'),np.full(n,100.,np.float64))
    np.save(path/(name+'_off.npy'),np.r_[0,np.cumsum([len(s) for s in encoded])].astype(np.int64))
    np.save(path/(name+'_smiles.npy'),np.frombuffer(b''.join(encoded),dtype=np.uint8))
    for suffix in ('lsid','lpmid','src_mask','np','lotus_refs','lsynonyms','src_observed'):
        if name=='pc' and suffix=='src_observed':continue
        np.save(prior/(name+'_'+suffix+'.npy'),np.zeros(n,np.float32))
diag.main(SimpleNamespace(payload=str(payload),input_root=str(inputs),output_root=str(out),max_seconds=30))
report=json.loads((out/'r68_pubchem_catalogue_diagnostic.json').read_text())
assert report['status']=='COMPLETE_CPU_DIAGNOSIS' and report['completed_windows']==20
assert report['totals']['rows']==120 and report['totals']['withdrawn_rows']==20
assert report['totals']['mask_unkeyable_assertion']==40
assert report['totals']['public_parser_would_reject']==20
assert report['totals']['public_score_key_would_reject']==40
assert report['totals']['possible_adapter_coercion_failure']==0
assert report['raw_input_type_counts']=={'str':120}
assert report['unique_input_smiles_inspected']==6 and report['anomaly_records']==40
records=[json.loads(x) for x in (out/'r68_pubchem_invalid_candidates.jsonl').read_text().splitlines()]
assert all(r['store']=='tier' and r['store_row'] in (2,3) for r in records)
assert all('mask_withdrawn' not in r for r in records)
summary=dict(status='PASS_SYNTHETIC_DIAGNOSTIC_CPU',real_query_data_read=False,models_loaded=False,
 tests=['valid_known_structure','valid_bytes_coercion_detected_not_classed_as_public_invalid',
 'parse_failure','parsed_but_inchi_unavailable','actual_public_window_function',
 'all_20_invented_windows_and_3_stores','aligned_priors','row_provenance','no_withdrawn_identity_records'],
 source_sha256=diag.sha(HERE/'pubchem_catalogue_preflight.py'),fixture=str(fixture),
 result_sha256=diag.sha(out/'r68_pubchem_catalogue_diagnostic.json'))
(HERE/'checks/PUBCHEM_CATALOGUE_PREFLIGHT_TESTS.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
