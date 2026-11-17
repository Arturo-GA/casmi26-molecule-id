"""Opaque identity-only G0 exposure update; never opens spectral arrays/scores."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import collections as C
import ctypes
import hashlib
import json
from pathlib import Path
import re
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=HERE.parent/'msn_supervision_20261116'
ORACLE=HERE.parent/'msn_oracle_20261116'
PREV=HERE.parent/'g0_remaining_catalogues_20261116'
sys.path.insert(0,str(SOURCE))
import census as resources
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key,plain_key
from rdkit import __version__
import pyarrow as pa
import pyarrow.parquet as pq
CPU0,WALL0=time.process_time(),time.monotonic()
TOKEN=re.compile(r'^[A-Z]{14}$')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def guard():
    m=resources.Mem();m.cb=ctypes.sizeof(m)
    assert resources.meminfo(resources.handle,ctypes.byref(m),m.cb)
    assert m.peak_ws<1800*1024**2 and time.process_time()-CPU0<120
    return m.peak_ws

def main():
    assert __version__=='2026.03.3'
    (HERE/'data').mkdir(parents=True,exist_ok=True)
    target_path=PREV/'data/target_membership_remaining_catalogues.parquet'
    expected_target='b0c143cd87f863ccf6c8b83544b6f8188a21d0852d6b543181ef94680629a666'
    assert sha(target_path)==expected_target==load(PREV/'VALIDATION.json')['result_sha256']
    source_summary=load(SOURCE/'summary.json')
    for name,field in (('metadata.jsonl','metadata_sha256'),('structure_mapping.json','structure_mapping_sha256')):
        assert sha(SOURCE/'data'/name)==source_summary[field]
    part=load(ORACLE/'PARTITION.json');freeze=load(ORACLE/'FREEZE.json');validation=load(ORACLE/'VALIDATION.json')
    assert sha(ORACLE/'PARTITION.json')==freeze['partition_sha256']
    assert sha(ORACLE/'data/identities.json')==part['identities_sha256']==freeze['identities_sha256']
    assert validation['status']=='PASS' and validation['fit_identities']==731
    assert sha(ORACLE/'run.py')==freeze['code_sha256']
    helper=ROOT/'tools/metric_key.py'
    assert sha(helper)==sha(ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/metric_key.py')
    assert sha(helper)==source_summary['metric_helper_sha256']
    pinned_paths=[target_path,PREV/'VALIDATION.json',SOURCE/'summary.json',SOURCE/'data/metadata.jsonl',
                  SOURCE/'data/structure_mapping.json',ORACLE/'PARTITION.json',ORACLE/'FREEZE.json',
                  ORACLE/'VALIDATION.json',ORACLE/'data/identities.json',helper]
    manifest={'scope':'opaque curator identity update; no spectra, weights, scores or reserves',
              'inputs':{str(p.relative_to(ROOT)):sha(p) for p in pinned_paths},
              'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'code_sha256':sha(__file__),
              'rdkit':__version__,'phase':'before_identity_crossmatch'}
    assert not (HERE/'FREEZE.json').exists()
    save(HERE/'FREEZE.json',manifest)
    target_table=pq.read_table(target_path,columns=['raw_key14','local_metric_key14','any_remaining_catalogue_present'])
    assert target_table.num_rows==21
    targets=[r for r in target_table.to_pylist() if not r['any_remaining_catalogue_present']]
    assert len(targets)==20
    for col in ('raw_key14','local_metric_key14'):
        assert len({r[col] for r in targets})==20 and all(TOKEN.fullmatch(r[col]) for r in targets)
    identities={r['metric_key']:r for r in load(ORACLE/'data/identities.json')}
    assert len(identities)==915
    fit={k for k,r in identities.items() if r['connected'] and r['unambiguous'] and r['split']=='train'}
    held={k for k,r in identities.items() if r['connected'] and r['unambiguous'] and r['split']=='heldout'}
    assert len(fit)==731 and len(held)==165 and not fit&held
    mapping=load(SOURCE/'data/structure_mapping.json');assert len(mapping)==919
    alias_index={name:C.defaultdict(set) for name in ('published','metric_inherited','metric_direct','derived_raw')}
    by_smiles={};raw_by_smiles={};direct_keys=set();direct_differences=0;direct_errors=0;raw_key_errors=0
    source_aliases=[]
    for record in mapping:
        guard();source_smiles=record['source_smiles'];inherited=record['metric_key']
        assert inherited in identities
        direct=metric_key(source_smiles);raw=plain_key(source_smiles)
        direct_errors+=direct is None;raw_key_errors+=raw is None
        direct_differences+=bool(direct and direct!=inherited)
        if direct:direct_keys.add(direct);alias_index['metric_direct'][direct].add(inherited)
        if raw:alias_index['derived_raw'][raw].add(inherited)
        alias_index['metric_inherited'][inherited].add(inherited)
        by_smiles[source_smiles]=inherited
        raw_by_smiles[source_smiles]=raw
        source_aliases.append({'inherited_key14':inherited,'direct_metric_key14':direct,'derived_raw_key14':raw})
    valid_msn=set();clean_ms2=set();published_tokens=set();row_count=0;published_raw_mismatch_smiles=set()
    for line in (SOURCE/'data/metadata.jsonl').open(encoding='utf-8'):
        r=json.loads(line);row_count+=1
        key=by_smiles[r['smiles']];token=r['inchikey'].split('-')[0]
        assert TOKEN.fullmatch(token)
        if raw_by_smiles[r['smiles']] and token!=raw_by_smiles[r['smiles']]:published_raw_mismatch_smiles.add(r['smiles'])
        alias_index['published'][token].add(key);published_tokens.add(token)
        if r['clean_ms2']:clean_ms2.add(key)
        if r['valid_path'] and int(r['ms_level'])>2:valid_msn.add(key)
        if row_count%1000==0:guard()
    connected={k for k,r in identities.items() if r['connected']}
    assert len(connected)==896 and connected<=valid_msn and connected<=clean_ms2
    all_aliases=C.defaultdict(set)
    for index in alias_index.values():
        for token,keys in index.items():all_aliases[token].update(keys)
    outputs=[]
    for target in targets:
        out={'raw_key14':target['raw_key14'],'local_metric_key14':target['local_metric_key14']}
        tokens={target['raw_key14'],target['local_metric_key14']}
        for repr_name,col in (('raw','raw_key14'),('metric','local_metric_key14')):
            for alias_name,index in alias_index.items():out[f'{repr_name}_vs_{alias_name}']=bool(index.get(target[col]))
        matching=set().union(*(all_aliases.get(token,set()) for token in tokens))
        out.update(C_new_catalogue_present=bool(matching),T_current_module_fit_present=bool(matching&fit),
                   T_current_module_heldout_present=bool(matching&held),L_valid_msn_identity_present=bool(matching&valid_msn),
                   L_clean_ms2_identity_present=bool(matching&clean_ms2),L_connected_path_identity_present=bool(matching&connected),
                   T_Bstar_status='UNKNOWN',source_identity_errors_require_unknown=bool(direct_errors or raw_key_errors))
        out['remaining_partial_absence']=not out['C_new_catalogue_present']
        assert all(not out[field] or out['C_new_catalogue_present'] for field in ('T_current_module_fit_present','T_current_module_heldout_present','L_valid_msn_identity_present','L_clean_ms2_identity_present','L_connected_path_identity_present'))
        outputs.append(out)
    output_path=HERE/'data/target_membership_msn_exposure.parquet'
    pq.write_table(pa.Table.from_pylist(outputs),output_path,compression='zstd')
    # The source alias audit remains private despite sources being public.
    pq.write_table(pa.Table.from_pylist(source_aliases),HERE/'data/source_alias_audit.parquet',compression='zstd')
    counts={key:sum(r[key] for r in outputs) for key in outputs[0] if isinstance(outputs[0][key],bool)}
    result={'status':'COMPLETE_G0_NOT_PASSED','target_identities':len(outputs),
            'source':{'inherited_metric_identities':len(identities),'public_smiles_aliases':len(mapping),
                      'published_raw_keys':len(published_tokens),'direct_metric_identities':len(direct_keys),
                      'published_vs_derived_raw_mismatch_aliases':len(published_raw_mismatch_smiles),
                      'direct_vs_inherited_alias_differences':direct_differences,'direct_metric_errors':direct_errors,
                      'derived_raw_errors':raw_key_errors,'metadata_rows':row_count,'valid_msn_reference_identities':len(valid_msn),
                      'clean_ms2_reference_identities':len(clean_ms2),'connected_reference_identities':len(connected),
                      'current_module_fit_identities':len(fit),'current_module_heldout_identities':len(held),
                      'current_module_other_catalogue_identities':len(identities)-len(fit|held),'ridges_trained_same_fit_population':6},
            'target_counts':counts,'T_Bstar_unknown_identities':20,'G0_passed':False,
            'C_T_L_global_absence_certified':False,'new_evaluation_or_training':False,'new_data_download_bytes':0,
            'output_sha256':sha(output_path),'source_alias_audit_sha256':sha(HERE/'data/source_alias_audit.parquet'),
            'freeze_sha256':sha(HERE/'FREEZE.json'),'resources':{'cpu_seconds':time.process_time()-CPU0,
             'wall_seconds':time.monotonic()-WALL0,'peak_working_set_bytes':guard(),'cpu_cores':1,'gpu_hours':0,'cloud_usd':0},
            'limits':['Current module exposure only; B* pretraining UNKNOWN','Reference identity does not prove matching acquisition/spectrum',
                      'No formula/noH/mass/fingerprint matching','Zero matches only retain partial absences, never natural novelty']}
    save(HERE/'SUMMARY.json',result)
    print(json.dumps(result))

if __name__=='__main__':main()
