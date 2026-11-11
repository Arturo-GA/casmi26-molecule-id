"""Single-control technical gate only. Never joins labels or computes performance.

Run only after root explicitly confirms download completion and the control
r68_complete.json hash. The original scientific evaluator remains unchanged.
"""
import argparse
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('r68_frozen_curator',HERE/'curator_evaluate.py')
cur=importlib.util.module_from_spec(spec);spec.loader.exec_module(cur)
EVALUATOR_SHA='cf499f963abcab724cc2b3eb8cff36df73778f331ca36ef791aeef932a6a9c3c'
PROTOCOL_SHA='558fd706f0c80ae55dfd29eeca8634f1ba47d6c370fc3b24822a1d2e11a43c67'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run-dir',type=Path,required=True)
    ap.add_argument('--freeze-sha256',required=True)
    ap.add_argument('--launch-manifest',type=Path,required=True)
    ap.add_argument('--launch-manifest-sha256',required=True)
    ap.add_argument('--panel',type=Path,default=cur.ROOT/'experiments/r67b_generation_repairs/panel')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--ack-control-download-and-freeze-notice',action='store_true')
    args=ap.parse_args()
    cur.check(args.ack_control_download_and_freeze_notice,'No explicit root download/freeze notice')
    cur.check(cur.sha(HERE/'curator_evaluate.py')==EVALUATOR_SHA,'Frozen evaluator changed')
    cur.check(cur.sha(HERE/'curator_protocol.txt')==PROTOCOL_SHA,'Scientific protocol changed')
    cur.check(cur.rdBase.rdkitVersion=='2026.03.3','Wrong official metric version')
    cur.check(not args.out.exists(),'Refuse overwrite of technical audit')
    panel=args.panel.resolve();manifest=cur.read(panel/'safe_manifest.json')
    for filename,field in (('queries.parquet','query_sha256'),('sample.csv','sample_sha256')):
        cur.check(cur.sha(panel/filename)==manifest[field],'Panel changed')
    launch=cur.launch_revision(args.launch_manifest.resolve(),args.launch_manifest_sha256,manifest)
    maskmeta=manifest['mask_payload'];maskpath=cur.inside(panel,maskmeta['reference_mask_relative_path'])
    lookup=cur.inside(panel,maskmeta['lookup_relative_path'])
    cur.check(cur.sha(maskpath)==maskmeta['reference_mask_sha256'] and cur.sha(lookup)==maskmeta['lookup_sha256'],'Mask/lookup changed')
    # Global unmapped exclusion closure is permitted; never open the answer ledger.
    guard=cur.IdentityCheck(cur.read(maskpath),lookup)
    sample=cur.pd.read_csv(panel/'sample.csv',dtype=str,keep_default_na=False)
    qids=set(sample.molecule_id);cur.check(len(qids)==len(sample)==20,'Wrong opaque query set')
    run=args.run_dir.resolve();arm=cur.ARMS[0]
    complete=cur.frozen_run(run,args.freeze_sha256,arm)
    runtime,receipts=cur.audit_runtime(run,complete,arm,qids,manifest,launch,args.launch_manifest_sha256)
    indexed,counters=cur.audit_predictions(run,complete,arm,qids,guard)
    cur.check(len(indexed)==20,'Incomplete single-control audit')
    # Intentionally discard candidate-level objects. No membership/group/truth join.
    del indexed,guard
    args.out.mkdir(parents=True)
    result=dict(utc=cur.utc(),status='PASS_SINGLE_CONTROL_TECHNICAL_ONLY',arm=arm,
        control_complete_sha256=args.freeze_sha256,launch_manifest_sha256=args.launch_manifest_sha256,
        evaluator_sha256=EVALUATOR_SHA,scientific_protocol_sha256=PROTOCOL_SHA,
        technical_driver_sha256=cur.sha(Path(__file__)),panel_manifest_sha256=cur.sha(panel/'safe_manifest.json'),
        validated_queries=20,runtime_receipts=receipts,independent_candidate_checks=counters,
        engine2_execution_mode='REUSED_SEALED_V2',engine2_recomputed=False,
        source_and_mask_technical_gate_passed=True,
        scientific_evaluation_performed=False,labels_joined=False,answer_file_opened=False,
        hidden_assignments_loaded=False,other_reserves_read=False,
        mass_arm_launched=False,submission=False,
        interpretation='Technical control success only; no accuracy/MRR or scientific-success claim. Both full freezes and explicit root authorization still required for later paired evaluation.')
    cur.save(args.out/'CONTROL_TECHNICAL_GATE.json',result)
    print(cur.json.dumps(result,indent=2))

if __name__=='__main__':main()
