"""Synthetic reuse metadata only: no cached predictions, panel or answers opened."""
import importlib.util,json
from pathlib import Path
from copy import deepcopy
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('curator',HERE/'curator_evaluate.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)

def main():
    expected=dict(cache_freeze_sha256='synthetic_freeze',cache_sha256='synthetic_cache',
        original_cell32_sha256='synthetic_original',cached_computation_cell32_sha256='synthetic_computation',
        actual_loader_sha256='synthetic_loader',origin_notebook='synthetic_origin',origin_version=2,
        current_payload_manifest_sha256='synthetic_current',computation_payload_manifest_sha256='synthetic_previous',
        query_sha256='synthetic_queries',sample_sha256='synthetic_sample',mask_sha256='synthetic_mask',
        lookup_sha256='synthetic_lookup',source_sha256='synthetic_source',copied_original_receipt_sha256='synthetic_receipt')
    valid=dict(expected,status='PASS_EXPLICIT_ENGINE2_REUSE',arm=e.ARMS[0],origin_arm=e.ARMS[0],
        computation_executed_this_run=False,loader_executed_this_run=True,both_original_arms_byte_identical=True,
        selection_by_outcome=False,metadata_and_order_preserved=True,remaining_forbidden=0,queries=20,
        labels_loaded=False,query_to_identity_mapping_loaded=False,training=False,gpu_used=False)
    e.check_reuse_contract(valid,expected,e.ARMS[0])
    for arm in e.ARMS:
        value=dict(valid,arm=arm);e.check_reuse_contract(value,expected,arm)
    cases=[('fresh computation claim',{'computation_executed_this_run':True}),
           ('different arm',{'arm':e.ARMS[1]}),('different cache',{'cache_sha256':'another_cache'}),
           ('different source queries',{'query_sha256':'another_query'}),
           ('wrong original manifest',{'computation_payload_manifest_sha256':'another_manifest'}),
           ('different origin selection',{'origin_arm':e.ARMS[1]}),('outcome selection',{'selection_by_outcome':True}),
           ('reconstructed metadata',{'metadata_and_order_preserved':False}),
           ('unexecuted loader',{'loader_executed_this_run':False}),
           ('changed original mask receipt',{'copied_original_receipt_sha256':'other_receipt'}),
           ('labels accessed',{'labels_loaded':True}),('GPU training replay',{'training':True,'gpu_used':True})]
    for label,change in cases:
        bad=deepcopy(valid);bad.update(change)
        try:e.check_reuse_contract(bad,expected,e.ARMS[0])
        except ValueError:continue
        raise AssertionError('Accepted invalid metadata: '+label)
    equal=dict(expected,actual_loader_sha256='synthetic_computation')
    try:e.check_reuse_contract(dict(valid,**{'actual_loader_sha256':'synthetic_computation'}),equal,e.ARMS[0])
    except ValueError:pass
    else:raise AssertionError('Conflated actual loader and prior computation')
    print(json.dumps(dict(status='PASS_SYNTHETIC_REUSE_METADATA_ONLY',rejected_cases=len(cases)+1,
                         real_predictions_read=False,labels_read=False,scientific_gate_changed=False)))

if __name__=='__main__':main()
