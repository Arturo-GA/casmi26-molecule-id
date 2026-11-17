"""Verify opaque G0 exposure receipts, no spectra/score/SMILES inspection."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import hashlib,json,sys,time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'msn_supervision_20261116'))
import census as resources  # Enforce the same single-logical-CPU affinity.
import pyarrow.parquet as pq
CPU0=time.process_time()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def main():
    freeze=load(HERE/'FREEZE.json');summary=load(HERE/'SUMMARY.json')
    assert all(sha(ROOT/path)==expected for path,expected in freeze['inputs'].items())
    assert sha(HERE/'run.py')==freeze['code_sha256']
    assert sha(HERE/'PROTOCOL.txt')==freeze['protocol_sha256']
    assert sha(HERE/'FREEZE.json')==summary['freeze_sha256']
    assert sha(HERE/'data/target_membership_msn_exposure.parquet')==summary['output_sha256']
    assert sha(HERE/'data/source_alias_audit.parquet')==summary['source_alias_audit_sha256']
    rows=pq.read_table(HERE/'data/target_membership_msn_exposure.parquet').to_pylist()
    assert len(rows)==20 and len({r['raw_key14'] for r in rows})==20
    targets=pq.read_table(ROOT/'experiments/g0_remaining_catalogues_20261116/data/target_membership_remaining_catalogues.parquet',
                          columns=['raw_key14','local_metric_key14'],filters=[('any_remaining_catalogue_present','=',False)]).to_pylist()
    assert {(r['raw_key14'],r['local_metric_key14']) for r in rows}=={(r['raw_key14'],r['local_metric_key14']) for r in targets}
    for key,count in summary['target_counts'].items():assert sum(r[key] for r in rows)==count
    assert all(r['T_Bstar_status']=='UNKNOWN' for r in rows)
    assert all(not r['T_current_module_fit_present'] or r['C_new_catalogue_present'] for r in rows)
    assert all(not r['L_valid_msn_identity_present'] or r['C_new_catalogue_present'] for r in rows)
    assert sum(r['remaining_partial_absence'] for r in rows)==20
    assert not summary['G0_passed'] and not summary['C_T_L_global_absence_certified']
    audit={'status':'PASS','scope':'identity-only inputs/outputs/accounting; no score or global exclusion claim',
           'target_rows':20,'new_catalogue_matches':0,'new_direct_fit_matches':0,'new_reference_identity_matches':0,
           'remaining_partial_absences':20,'T_Bstar_unknown':20,'G0_passed':False,
           'source_input_hashes_verified':len(freeze['inputs']),'source_direct_identity_parity':True,
           'summary_sha256':sha(HERE/'SUMMARY.json'),'validator_sha256':sha(__file__),
           'cpu_seconds':time.process_time()-CPU0}
    (HERE/'VALIDATION.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(audit))

if __name__=='__main__':main()
