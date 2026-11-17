"""Verify only saved headers/receipts/layout. No new network or target access."""
import hashlib,json,math,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;CPU0=time.process_time()
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
probe=json.loads((HERE/'PROBE.json').read_text());additional=json.loads((HERE/'ADDITIONAL.json').read_text())
provenance=json.loads((HERE/'FORMULA_PROVENANCE.json').read_text());layout=json.loads((HERE/'FORMULA_RANGE_PLAN.json').read_text())
assert probe['status']=='RANGE_AND_SCHEMA_VERIFIED' and len(probe['arrays'])==3
for r in probe['probes']:
    assert r['status']==206 and r['body_bytes']==r['expected_bytes']==r['range'][1]-r['range'][0]+1
for r in probe['arrays']:
    name=Path(r['file']).name
    head=(HERE/'data'/(name+'.head.bin')).read_bytes();tail=(HERE/'data'/(name+'.tail.bin')).read_bytes()
    assert hashlib.sha256(head+tail).hexdigest()==r['sha256_head_tail'] and r['mounted_head_tail_match']
for r in probe['small_files']+additional['files']+provenance['files']:
    assert digest(HERE/'data'/r['file_name'])==r['file_sha256']
index=json.loads((HERE/'data/INDEX.json').read_text());spec=index['collections']['pubchem'];end=0
for part in spec['parts']:
    assert part['start']==end;end+=part['rows']
assert end==spec['rows']==probe['arrays'][0]['shape'][0]
formula_bytes=sum(math.prod(p['arrays']['formula_ids']['shape'])*np.dtype(p['arrays']['formula_ids']['dtype']).itemsize for p in spec['parts'])
dic=spec['formula_dictionary'];dictionary_bytes=math.prod(dic['shape'])*np.dtype(dic['dtype']).itemsize
inventory=json.loads((HERE/'INVENTORY.json').read_text());declared=json.loads((HERE/'data/FORMULA_COUNTS.json').read_text())
summary={'status':'SELECTIVE_ACCESS_FEASIBLE_CANONICAL_ABSENCE_NOT_CLOSED','g0_passed':False,'target_rows_read':0,
         'dataset':inventory['dataset'],'version':13,'rows':spec['rows'],'arrays':probe['arrays'],
         'range_requests':len(probe['probes']),'range_requests_all_206_exact':True,'head_tail_mount_matches':3,
         'full_array_hashes_verified':False,'declared_full_hashes_unverified':declared['alignment'],
         'formula_index':{'dictionary_rows':dic['shape'][0],'dictionary_bytes':dictionary_bytes,'row_id_bytes':formula_bytes,
                          'parts':len(spec['parts']),'inverse_formula_rows_index_observed':False,'canonical_key_index_observed':False,
                          'formula_contract':declared['formula_definition']},
         'positive_query_route':'Version-pinned Range binary search on mass; read every offset in interval and exact SMILES byte spans; canonicalize only selected rows under frozen metric contract.',
         'absence_limit':'Raw exact mass is not proven invariant for all InChIKey14-equivalent structures; isotopic/protonation layers are omitted from first14. Original mass-generation contract/global order not independently certified.',
         'heavy_composition_route':{'technical_geometry_pass':True,'dict_plus_ids_bytes':layout['dict_plus_ids_bytes'],'dict_ids_status_bytes':layout['dict_ids_status_bytes'],
            'requires_fingerprint_payload':False,'semantic_alignment_contract_still_pending':True,'plan_sha256':digest(HERE/'FORMULA_RANGE_PLAN.json')},
         'downloaded_dataset_body_bytes':provenance['total_body_bytes_with_probe'],
         'recorded_successful_cpu_seconds_before_verification':sum(x['resources']['cpu_seconds'] for x in (inventory,probe,additional,provenance)),
         'verification_cpu_seconds':time.process_time()-CPU0,
         'recorded_max_peak_working_set_bytes':max(x['resources']['peak_working_set_bytes'] for x in (inventory,probe,additional)),
         'failed_launch_cpu_measured':False,'failed_launches_preserved':['ATTEMPT_01.json','ATTEMPT_02.json'],
         'gpu_hours':0,'cloud_usd':0,'source_sha256':{name:digest(HERE/name) for name in ('PROTOCOL.txt','AMENDMENT_01.txt','AMENDMENT_02.txt','SELECTION.json','PROBE.json','ADDITIONAL.json','FORMULA_PROVENANCE.json','SOURCE_EXCERPTS.json')},
         'verification_code_sha256':digest(Path(__file__))}
(HERE/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
(HERE/'VALIDATION.json').write_text(json.dumps({'status':'PASS_METADATA_ONLY','summary_sha256':digest(HERE/'SUMMARY.json'),
    'nine_range_responses_exact':True,'three_head_tail_receipts_match':True,'all_downloaded_small_file_hashes_match':True,
    'formula_layout_contiguous_nonoverlap':layout['status'],'no_array_body_canonicalization':True,'targets_read':0,
    'full_catalogue_or_canonical_absence_verified':False},indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:summary[k] for k in ('status','rows','range_requests','downloaded_dataset_body_bytes','formula_index','recorded_successful_cpu_seconds_before_verification','verification_cpu_seconds')}))
