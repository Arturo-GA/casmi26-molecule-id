"""Release only the R68 control after real-input and current-source checks.

Reads technical reports and public invalid inputs, never answer tables.
No remote operations; the experimental arm remains blocked.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    output = HERE / 'cpu_pubchem_preflight/output_v3'
    report_path = output / 'r68_pubchem_catalogue_diagnostic_v3.json'
    report = read(report_path)
    assert report['status'] == 'COMPLETE_CPU_DIAGNOSIS'
    assert report['stop_reason'] == 'all_20_windows_complete'
    assert report['completed_windows'] == 20
    assert [w['query_index'] for w in report['windows']] == list(range(20))
    assert report['completed_processing_order'] == [18, 19]
    assert report['answers_loaded'] is False and report['scientific_policy_changed'] is False
    assert report['diagnostic_script_sha256'] == sha(HERE / 'pubchem_catalogue_preflight_v3.py')
    prior_dir = HERE / 'cpu_pubchem_preflight/output_v2'
    prior_path = prior_dir / 'r68_pubchem_catalogue_diagnostic_v2.json'
    prior = read(prior_path)
    assert report['prior_report_sha256'] == sha(prior_path)
    assert report['input_sha256'] == prior['input_sha256']
    assert report['source_pins'] == prior['source_pins']
    for name, digest in report['input_sha256'].items():
        assert sha(HERE / 'revisions/v2/upload' / name) == digest, name
    totals = report['cumulative_complete_window_totals']
    assert totals.get('public_metric_key_disagreement', 0) == 0
    assert totals.get('possible_adapter_coercion_failure', 0) == 0
    for category in ('public_parser_would_reject', 'public_score_key_would_reject',
                     'metric_key_none', 'mask_unkeyable_assertion'):
        assert totals.get(category, 0) == totals.get('anomaly', 0), category
    records = []
    for directory, source in ((prior_dir, prior), (output, report)):
        path = directory / source['anomaly_file']
        assert sha(path) == source['anomaly_sha256']
        records += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in records:
        assert row['reason'] == 'smiles_parse_or_sanitize_failure'
        assert row['public_parser_would_reject'] and row['public_score_key_would_reject'] and row['metric_key_none']
        assert row['raw_input_type'] == 'str'
        assert not row['possible_adapter_coercion_failure'] and not row['public_metric_key_disagreement']
    parity_path = HERE / 'checks/PUBCHEM_PARSER_DEFER_TESTS.json'
    parity = read(parity_path)
    assert parity['status'] == 'PASS_EXACT_PUBLIC_PROBE_PARITY'
    assert sha(HERE / 'pubchem_mask.py') == parity['pubchem_mask_sha256']
    observed = {row['smiles_sha256'] for row in records}
    assert observed <= set(parity['all_observed_public_invalid_sha256']), 'New invalid input requires parity review'
    integration_path = HERE / 'checks/ENGINE2_REUSE_INTEGRATION_TEST_RESULTS.json'
    integration = read(integration_path)
    assert integration['status'] == 'PASS' and integration['actual_cache_loader_executed'] is True
    for name, digest in integration['source_hashes'].items():
        assert sha(HERE / name) == digest, name
    gate = read(HERE / 'GPU_RELEASE_GATE.json')
    gate.update(status='CONTROL_READY_AFTER_INPUT_AUDIT', real_query_windows_validated=20,
                control_ready=True, mass_arm_ready=False, engine2_reuse_integrated=True,
                public_probe_parity_cases=parity['cases'], no_new_launch_this_turn=False,
                reason='Real20 input windows plus source-bound parity and explicit cache integration passed; control only.')
    gate['recovery_evidence'] = dict(
        utc=datetime.now(timezone.utc).isoformat(), report_sha256=sha(report_path),
        complete_window_rows=totals['rows'], distinct_invalid_smiles=len(observed),
        parity_report_sha256=sha(parity_path), integration_report_sha256=sha(integration_path),
        public_source_pins=report['source_pins'], labels_loaded=False,
        control_must_complete_before_experimental_arm=True)
    (HERE / 'GPU_RELEASE_GATE.json').write_text(json.dumps(gate, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(gate['recovery_evidence'], indent=2))


if __name__ == '__main__':
    main()
