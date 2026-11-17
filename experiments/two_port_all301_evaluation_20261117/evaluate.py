"""TC02: four complete generated lists before any current-query truth access."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
import time
CPU0 = time.process_time()
WALL0 = time.monotonic()
import collections
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import threading
import traceback
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / 'data'
GEN = ROOT / 'experiments/two_port_all301_20261117'
TC01 = ROOT / 'experiments/two_port_composition_20261117'
CORE = ROOT / 'experiments/two_port_generator_core_20261117'
TG02 = ROOT / 'experiments/transform_compositional_all301_20261117'
PREVIOUS_EVAL = ROOT / 'experiments/generator_full_development_evaluation_20261117'
QUERY = ROOT / 'experiments/generator_full_development_queries_20261117'
COS = ROOT / 'experiments/generator_full_development_retrieval_20261117'
FS = ROOT / 'experiments/fragment_subgraph_signal_20261117'
ARMS = ('TWO_COS', 'TWO_PRIOR', 'TWO_GRAPH', 'ONE_COS_MATCHED')
HELPER_SHA = '1e0382afba554c23d35771205ae1c35976617ceee32c9d2ab639e3013d883681'
CORE_SHA = '6ebe8b0e07b16de5f63bf5ced21dc4a23d0cface42fe445a38a1131f565b38d6'
TRUTH_SHA = '8be9f8f77ea6cf3f4b7a133ccfc69c72195a3e12567ee9c58625b6577f00f15e'
GROUP_SHA = '997367003294474936eb8a480d34e7e98e041b931de6cf2ef0b31514e6fbe1c0'
TG02_PRODUCTS_SHA = '0703df3c05ceda2c31a0943a76b6bb555f8471e4b4775e42a598fe715e0b6c66'
TG02_EVAL_FREEZE_SHA = '6d5c37a219d15d8cae2362d619f95fc5d57128780be61274a36f27327150ba30'
COS_FREEZE_SHA = '974814d6b49ce5646630b2dbaac89b136b72afd287c29184405d17cd9f68cd89'
KEY = re.compile(r'[A-Z]{14}\Z')
SEED = 20261117
CPU_CAP = 120.


def guard():
    if time.process_time() - CPU0 >= CPU_CAP - 2:
        raise TimeoutError('TC02 evaluator120CPU cap approaching')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(65536), b''):
            guard()
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            guard()
            yield json.loads(line)


def controls():
    sys.path.insert(0, str(ROOT / 'experiments/pubchem_membership_20261116'))
    import check_membership as limits
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    assert kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 2)
    limits.MEMORY_LIMIT = 2 * 1024**3
    return limits, limits.resource_limits()


def audited_functions():
    """Import previously audited pure functions, without running either main."""
    frozen = read(PREVIOUS_EVAL / 'FREEZE.json')
    assert sha(PREVIOUS_EVAL / 'FREEZE.json') == TG02_EVAL_FREEZE_SHA
    assert sha(PREVIOUS_EVAL / 'evaluate.py') == frozen['code_sha256']
    spec = importlib.util.spec_from_file_location('tc02_audited_tg02_functions', PREVIOUS_EVAL / 'evaluate.py')
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    previous.DATA = DATA  # Isolated imported module; no old file is modified.
    previous.guard = guard
    return previous, previous.pure_metrics()


def bootstrap(values, groups):
    unique = np.unique(groups)
    counts = np.asarray([np.sum(groups == g) for g in unique])
    sums = np.stack([values[groups == g].sum(0) for g in unique])
    rng = np.random.default_rng(SEED)
    samples = np.empty((1000,) + values.shape[1:])
    for i in range(1000):
        if i % 100 == 0:
            guard()
        sampled = rng.integers(len(unique), size=len(unique))
        samples[i] = sums[sampled].sum(0) / counts[sampled].sum()
    return np.quantile(samples, [.025, .975], axis=0).tolist()


def historical_tg02(ids, truth, primary_hit):
    """Secondary old numeric outcomes only, called after the current four-list seal."""
    summary = read(PREVIOUS_EVAL / 'SUMMARY.json')
    assert summary['status'] == 'COMPLETE' and summary['freeze_sha256'] == TG02_EVAL_FREEZE_SHA
    frozen = read(PREVIOUS_EVAL / 'FREEZE.json')
    assert frozen['products_freeze_sha256'] == TG02_PRODUCTS_SHA
    assert frozen['truth_cache_sha256_expected'] == TRUTH_SHA
    path = PREVIOUS_EVAL / 'data/query_metrics.npz'
    assert sha(path) == summary['private_metrics_sha256']
    with np.load(path, allow_pickle=False) as data:
        assert np.array_equal(data['query_id'], np.asarray(ids))
        assert np.array_equal(data['true_metric_key'], truth)
        arms = data['arms'].tolist()
        previous_values = data['metrics'][:, arms.index('COSINE_1TO1')]
    hits = previous_values[:, 0].astype(bool)
    np.save(DATA / 'TG02_historical_hits.npy', hits, allow_pickle=False)
    return {'status': 'VALIDATED_HISTORICAL_TG02_ALL301',
            'historical_covered_queries': int(hits.sum()),
            'historical_metric_means': previous_values.mean(0).tolist(),
            'TWO_COS_covered_historically_missing': int(np.sum(primary_hit & ~hits)),
            'historical_only_covered': int(np.sum(hits & ~primary_hit)),
            'oracle_union_covered_queries': int(np.sum(hits | primary_hit)),
            'same_matched_vocabulary_or_product_scope': False,
            'only_port_number_changed': False, 'executable_fused_ranking': False,
            'B_star_comparison': False, 'private_metrics_sha256': sha(path)}


def provenance(seal):
    assert seal['status'].startswith('COMPLETE')
    assert set(seal['arms']) == set(ARMS) and seal['queries'] == 301 and seal['records'] == 1204
    assert seal['helper_sha256'] == HELPER_SHA == sha(ROOT / 'tools/metric_key.py')
    assert seal['core_sha256'] == CORE_SHA == sha(CORE / 'core.py')
    assert seal['query_structures_or_truth_read'] is False
    assert seal['phase2_freeze_sha256'] == sha(GEN / 'GENERATION_FREEZE.json')
    assert seal['code_sha256'] == sha(GEN / 'generate.py')
    assert seal['protocol_sha256'] == sha(GEN / 'PROTOCOL.txt')
    assert {'products.jsonl', 'query_indices.npy', 'metric_cache.jsonl'} <= set(seal['files'])
    for name, entry in seal['files'].items():
        assert Path(name).name == name
        path = GEN / 'data' / name
        assert path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256']
    assert seal['query_export_summary_sha256'] == sha(QUERY / 'SUMMARY.json')
    assert seal['query_ids_sha256'] == sha(QUERY / 'data/query_ids.json')
    assert seal['query_metadata_sha256'] == sha(QUERY / 'data/query_metadata.npz')
    assert seal['cos_scores_freeze_sha256'] == COS_FREEZE_SHA == sha(COS / 'SCORES_FREEZE.json')
    assert seal['tg02_products_freeze_sha256'] == TG02_PRODUCTS_SHA == sha(TG02 / 'PRODUCTS_FREEZE.json')
    old_seal = read(TG02 / 'PRODUCTS_FREEZE.json')
    assert seal['graph_effectiveness'] == old_seal['graph_effectiveness']
    assert seal['ranked_anchors_sha256'] == old_seal['files']['ranked_anchors.jsonl']['sha256'] == sha(TG02 / 'data/ranked_anchors.jsonl')
    assert seal['tc01_summary_sha256'] == sha(TC01 / 'SUMMARY.json')
    tc_summary = read(TC01 / 'SUMMARY.json')
    assert tc_summary['status'] == 'COMPLETE_GATE_PASS' and tc_summary['gate_pass']
    assert seal['tc01_partition_sha256'] == tc_summary['outputs']['partition.json'] == sha(TC01 / 'data/partition.json')
    assert seal['tc01_fit_rules_sha256'] == tc_summary['outputs']['fit_rules.jsonl'] == sha(TC01 / 'data/fit_rules.jsonl')
    assert seal['matched_one_port_rules_sha256'] == sha(GEN / 'data/matched_one_port_rules.json')
    preparation = read(GEN / 'PREPARATION_SUMMARY.json')
    generation = read(GEN / 'GENERATION_SUMMARY.json')
    assert preparation['status'] == 'READY_SELECTED_REFERENCE_INVENTORIES_MATCHED_FIT_NO_PRODUCTS'
    assert generation['status'] == seal['status']
    assert seal['preparation_summary_sha256'] == sha(GEN / 'PREPARATION_SUMMARY.json')
    manifest_path = GEN / 'data/preparation_manifest.json'
    assert sha(manifest_path) == preparation['manifest_sha256'] == seal['preparation_manifest_sha256']
    manifest = read(manifest_path)
    assert manifest['status'] == preparation['status']
    assert manifest['preparation_freeze_sha256'] == sha(GEN / 'PREPARATION_FREEZE.json')
    prepared_freeze = read(GEN / 'PREPARATION_FREEZE.json')
    assert sha(GEN / 'prepare.py') == prepared_freeze['code_sha256']
    assert sha(GEN / 'PROTOCOL.txt') == prepared_freeze['protocol_sha256']
    assert manifest['source_hashes'] == prepared_freeze['source_hashes']
    assert manifest['core_sha256'] == prepared_freeze['core_sha256'] == CORE_SHA
    assert manifest['helper_sha256'] == prepared_freeze['helper_sha256'] == HELPER_SHA
    for filename in ('matched_one_port_rules.json', 'oriented_rules.json'):
        path = GEN / 'data' / filename
        assert sha(path) == manifest['files'][filename]['sha256']
        assert path.stat().st_size == manifest['files'][filename]['bytes']
    for source, expected in (
            ('tc01_summary', seal['tc01_summary_sha256']),
            ('tc01_partition', seal['tc01_partition_sha256']),
            ('tc01_fit_rules', seal['tc01_fit_rules_sha256']),
            ('tg02_products_freeze', TG02_PRODUCTS_SHA),
            ('tg02_ranked_anchors', seal['ranked_anchors_sha256'])):
        assert manifest['source_hashes'][source] == expected
    tg01 = ROOT / 'experiments/transform_compositional_generator_20261117'
    assert manifest['source_hashes']['tg01_summary'] == sha(tg01 / 'SUMMARY.json')
    tg01_summary = read(tg01 / 'SUMMARY.json')
    assert manifest['source_hashes']['tg01_certificates'] == tg01_summary['outputs']['certificates.jsonl']['sha256']
    assert sha(tg01 / 'data/certificates.jsonl') == manifest['source_hashes']['tg01_certificates']
    assert generation['products_freeze_sha256'] == sha(GEN / 'PRODUCTS_FREEZE.json')
    assert generation['prior_preparation_cpu_seconds'] == preparation['cpu_seconds_this_worker'] <= 1200
    # Same scientific run, with the failed nine-list prefix and its CPU preserved.
    attempts = seal['previous_generation_attempts']
    assert len(attempts) == 1 and attempts[0]['summary_relpath'] == 'attempt01/GENERATION_SUMMARY.json'
    failed_path = GEN / attempts[0]['summary_relpath']
    assert sha(failed_path) == attempts[0]['sha256'] == seal['failed_attempt_summary_sha256']
    failed = read(failed_path)
    assert failed['status'] == 'INCOMPLETE_UNKNOWN_NO_EVALUATION' and failed['records'] == 9
    assert failed['query_structures_or_truth_read'] is False
    failed_cpu = float(failed['cpu_seconds_this_worker'])
    assert failed_cpu == attempts[0]['cpu_seconds_this_worker'] == seal['failed_attempt_cpu_seconds'] == generation['failed_attempt_cpu_seconds'] == 1.84375
    assert failed['prior_preparation_cpu_seconds'] == preparation['cpu_seconds_this_worker']
    original_freeze = read(GEN / 'attempt01/GENERATION_FREEZE.json')
    assert sha(GEN / 'attempt01/generate.py') == original_freeze['code_sha256']
    assert sha(GEN / 'attempt01/PROTOCOL.txt') == original_freeze['protocol_sha256'] == seal['protocol_sha256']
    current_freeze = read(GEN / 'GENERATION_FREEZE.json')
    assert current_freeze['attempt_number'] == 2 and current_freeze['failed_attempt_cpu_seconds'] == failed_cpu
    assert current_freeze['source_hashes']['failed_attempt_summary'] == sha(failed_path)
    assert sha(GEN / 'TECHNICAL_AMENDMENT_01.txt') == seal['technical_amendment_sha256'] == current_freeze['source_hashes']['technical_amendment']
    prefix_path = GEN / 'attempt01/data/products.jsonl'
    assert sha(prefix_path) == current_freeze['source_hashes']['failed_attempt_prefix']
    old_prefix = prefix_path.read_bytes().splitlines()
    assert len(old_prefix) == generation['failed_prefix_records_reproduced_identically'] == 9
    with (GEN / 'data/products.jsonl').open('rb') as stream:
        assert [stream.readline().rstrip(b'\r\n') for _ in range(9)] == old_prefix
    attempt = read(GEN / 'CURRENT_ATTEMPT.json')
    assert attempt['attempt'] == 2 and attempt['status'] == 'COMPLETE' and attempt['authority'] == 'PRODUCTS_FREEZE.json'
    prior = float(preparation['cpu_seconds_this_worker']) + failed_cpu + float(generation['cpu_seconds_this_worker'])
    assert prior >= 0 and abs(prior - seal['measured_phase_cpu_seconds']) < 1e-9
    assert abs(prior - generation['measured_phase_cpu_seconds']) < 1e-9 and prior + 150 <= 3600
    return old_seal, generation, prior


def graph_roster(old_seal):
    reference = read(TG02 / 'data/reference_manifest.json')
    metadata = TG02 / 'data/reference_metadata.npz'
    assert sha(TG02 / 'data/reference_manifest.json') == old_seal['reference_manifest_sha256']
    assert sha(metadata) == reference['files']['reference_metadata.npz']['sha256']
    with np.load(metadata, allow_pickle=False) as data:
        permutation, groups = data['structure_permutation'], data['group_id']
    assert np.array_equal(np.sort(permutation), np.arange(52189))
    assert np.array_equal(groups, groups[permutation])
    assert hashlib.sha256(permutation.astype('<i4').tobytes()).hexdigest() == old_seal['structure_permutation_sha256']
    ranked = {}
    effective = changed_total = 0
    for r in rows(TG02 / 'data/ranked_anchors.jsonl'):
        q = int(r['query'])
        assert q in range(301) and q not in ranked
        cos = np.asarray(r['cos_ids'], np.int32)
        mapped = np.asarray(r['mapped_ids'], np.int32)
        prior = np.asarray(r['prior_ids'], np.int32)
        assert len(cos) == len(mapped) <= 25 and len(prior) <= 25
        assert len(np.unique(cos)) == len(cos) and len(np.unique(prior)) == len(prior)
        assert ((cos >= 0) & (cos < 52189)).all() and ((prior >= 0) & (prior < 52189)).all()
        assert np.array_equal(permutation[cos], mapped)
        changed = int(np.sum(cos != mapped))
        assert changed == r['changed_count']
        effective += len(cos) == 25 and changed >= 13
        changed_total += changed
        ranked[q] = r
    assert set(ranked) == set(range(301))
    assert effective == old_seal['graph_effectiveness']['queries_with_at_least13_changed_of25'] == 71
    assert old_seal['graph_effectiveness']['gate_pass'] and effective >= 50
    return effective, changed_total


def validate_products(metrics):
    records, normalized, texts = {}, {}, set()
    text_keys = {}
    counts = {a: collections.Counter() for a in ARMS}
    for record in rows(GEN / 'data/products.jsonl'):
        arm, q = record['arm'], int(record['query'])
        assert arm in ARMS and q in range(301) and (arm, q) not in records
        assert 0 <= record['attempts'] <= 4096 and isinstance(record['truncated'], bool)
        candidates, duplicates = metrics.normalize(record['products'])
        assert bool(candidates) == (record.get('abstention') is None)
        for product in record['products']:
            assert isinstance(product.get('paths'), list) and product['paths']
            if 'aliases' in product:
                assert isinstance(product['aliases'], list) and product['aliases']
                assert product['smiles'] in product['aliases']
            aliases = [product['smiles'], *product.get('aliases', [])]
            for path in product.get('paths', []):
                assert isinstance(path, dict) and isinstance(path.get('product_smiles'), str)
                aliases.append(path['product_smiles'])
            for text in aliases:
                assert isinstance(text, str) and text
                assert text not in text_keys or text_keys[text] == product['metric_key']
                texts.add(text)
                text_keys[text] = product['metric_key']
        records[arm, q], normalized[arm, q] = record, candidates
        counts[arm].update(queries=1, products_emitted=len(record['products']), unique_products=len(candidates),
                           alias_duplicates=duplicates, abstentions=int(not candidates),
                           truncated_queries=int(record['truncated']), attempts=record['attempts'])
    assert set(records) == {(a, q) for a in ARMS for q in range(301)}
    cache = {}
    cache_count = 0
    for entry in rows(GEN / 'data/metric_cache.jsonl'):
        cache_count += 1
        text = entry['smiles']
        if text not in texts:
            continue
        key = entry['metric_key']
        assert isinstance(key, str) and KEY.fullmatch(key)
        assert text not in cache or cache[text] == key
        cache[text] = key
    assert cache == text_keys
    changed_sets = sum({k for k, _ in normalized[ARMS[0], q]} != {k for k, _ in normalized[ARMS[2], q]} for q in range(301))
    return normalized, counts, changed_sets, {'cache_rows_scanned': cache_count,
                'emitted_exact_texts_including_aliases_and_paths': len(texts),
                'matched_entries': len(cache), 'mismatches': 0, 'chemistry_recomputed': 0}


def main():
    DATA.mkdir(exist_ok=True)
    assert not (HERE / 'FREEZE.json').exists(), 'Preserve previous attempt and CPU'
    limits, control = controls()
    previous, metrics = audited_functions()
    seal = read(GEN / 'PRODUCTS_FREEZE.json')
    old_seal, generation, prior = provenance(seal)
    ids = read(QUERY / 'data/query_ids.json')
    assert isinstance(ids, list) and len(ids) == len(set(ids)) == 301 and ids == sorted(ids)
    assert np.array_equal(np.load(GEN / 'data/query_indices.npy', allow_pickle=False), np.arange(301))
    with np.load(QUERY / 'data/query_metadata.npz', allow_pickle=False) as data:
        groups, domain = data['group'], data['domain_ok']
    assert groups.shape == domain.shape == (301,)
    save(HERE / 'FREEZE.json', {'before_current_truth_and_historical_outcomes': True,
        'code_sha256': sha(__file__), 'protocol_sha256': sha(HERE / 'PROTOCOL.txt'),
        'products_freeze_sha256': sha(GEN / 'PRODUCTS_FREEZE.json'),
        'audited_tg02_functions_sha256': sha(PREVIOUS_EVAL / 'evaluate.py'),
        'pure_metrics_source_sha256': sha(previous.OLD / 'evaluate.py'),
        'truth_cache_sha256_expected': TRUTH_SHA, 'groups_cache_sha256_expected': GROUP_SHA,
        'prior_current_phase_cpu_seconds': prior, 'cpu_cap_evaluator': CPU_CAP,
        'audit_reserved': 30, 'phase_cap': 3600, 'controls': control, 'pid': os.getpid()})
    done = threading.Event()
    def monitor():
        while not done.wait(.1):
            if time.process_time() - CPU0 >= CPU_CAP:
                save(HERE / 'WATCHDOG.json', {'status': 'INCOMPLETE', 'cpu_seconds': time.process_time() - CPU0,
                                             'prior_current_phase_cpu_seconds': prior})
                os._exit(124)
    threading.Thread(target=monitor, daemon=True).start()
    state = {'status': 'INCOMPLETE', 'query_truth_opened': False}
    try:
        effective, changed_anchors = graph_roster(old_seal)
        normalized, counts, changed_sets, cache_audit = validate_products(metrics)
        if 'queries_with_changed_product_set' in generation:
            assert changed_sets == generation['queries_with_changed_product_set']
        save(HERE / 'LISTS_VALIDATED.json', {'records': 1204, 'queries': 301, 'arms': list(ARMS),
            'product_cache_audit': cache_audit, 'query_truth_opened': False,
            'products_freeze_sha256': sha(GEN / 'PRODUCTS_FREEZE.json'),
            'graph_effective_queries': effective, 'graph_changed_anchor_assignments': changed_anchors})
        # This is the first access to current-query truth in this experiment.
        state['query_truth_opened'] = True
        truth = previous.truth_keys_only(ids)
        assert sha(FS / 'data/dev_groups.json') == GROUP_SHA
        known_groups = read(FS / 'data/dev_groups.json')
        assert set(known_groups) == set(ids) and np.array_equal(groups, np.asarray([known_groups[q] for q in ids]))
        values = np.asarray([[metrics.metrics(normalized[arm, q], truth[q]) for arm in ARMS] for q in range(301)])
        lengths = np.asarray([[len(normalized[arm, q]) for arm in ARMS] for q in range(301)])
        np.savez(DATA / 'query_metrics.npz', query_index=np.arange(301), query_id=np.asarray(ids),
                 group=groups, true_metric_key=truth, metrics=values, list_lengths=lengths, arms=np.asarray(ARMS))
        hit = values[:, 0, 0].astype(bool)
        covered_groups = len(np.unique(groups[hit]))
        absolute = int(hit.sum()) >= 10 and covered_groups >= 4
        numeric_gate = bool(absolute)
        comparisons = {}
        for j, arm in enumerate(ARMS[1:], 1):
            delta = values[:, 0] - values[:, j]
            rescues = (values[:, 0, 0] == 1) & (values[:, j, 0] == 0)
            losses = (values[:, 0, 0] == 0) & (values[:, j, 0] == 1)
            item = {'net_coverage_queries': int(delta[:, 0].sum()),
                    'coverage_rescues': int(rescues.sum()), 'coverage_losses': int(losses.sum()),
                    'mean_metric_differences': delta.mean(0).tolist(),
                    'paired_group_bootstrap95': bootstrap(delta, groups)}
            item['numeric_gate_pass'] = item['net_coverage_queries'] >= 5 and item['mean_metric_differences'][2] >= .01
            numeric_gate = numeric_gate and item['numeric_gate_pass']
            comparisons[arm] = item
        passed = bool(numeric_gate and effective >= 50)
        state.update(status='COMPLETE', decision='PASS_ALL301_DEVELOPMENT_GATE' if passed else 'NO_PASS',
            generation_gate_pass=passed, numerical_outcome_gate_pass=bool(numeric_gate),
            graph_effectiveness_gate_pass=True, graph_effective_queries=effective,
            graph_changed_anchor_assignments=changed_anchors, graph_queries_with_changed_product_set=changed_sets,
            queries=301, groups=len(np.unique(groups)), two_cos_covered_queries=int(hit.sum()),
            two_cos_covered_groups=covered_groups, two_cos_absolute_gate_pass=bool(absolute),
            metric_order=['coverage25', 'top1', 'mrr25'],
            arms={arm: {'means': values[:, j].mean(0).tolist(), 'counts': dict(counts[arm])} for j, arm in enumerate(ARMS)},
            comparisons=comparisons, descriptive_group_bootstrap95=bootstrap(values, groups),
            bootstrap_replicates=1000, bootstrap_seed=SEED, product_cache_audit=cache_audit,
            query_domain_valid=int(domain.sum()), all301_in_denominator=True, oracle_editable_anchor_filter=False,
            query_key_scalars_decoded=301, protected199_values_decoded=0, query_full_smiles_or_scaffold_decoded=False,
            matched_one_port_fit_population=True, common_product_core_fraction_constraint=True,
            external_catalogue_novelty_audited=False, B_star_comparison=False,
            scope='Previously observed historical301 development, not independent confirmation',
            private_metrics_sha256=sha(DATA / 'query_metrics.npz'))
        for name, function in (
                ('historical_TG02', lambda: historical_tg02(ids, truth, hit)),
                ('historical_V589', lambda: previous.historical_v589(ids, hit))):
            try:
                state[name] = function()
            except Exception as error:
                state[name] = {'status': 'UNAVAILABLE_CHAIN_NOT_VALIDATED',
                               'error_type': type(error).__name__, 'primary_result_unchanged': True}
    except BaseException as error:
        state['error_type'] = type(error).__name__
        state['error_frames'] = [{'file': Path(f.filename).name, 'line': f.lineno, 'function': f.name}
                                 for f in traceback.extract_tb(error.__traceback__)]
    finally:
        elapsed = time.process_time() - CPU0
        state.update(cpu_seconds=elapsed, measured_current_phase_cpu_seconds=prior + elapsed,
                     prior_preparation_cpu_seconds=generation['prior_preparation_cpu_seconds'],
                     failed_generation_cpu_seconds=generation['failed_attempt_cpu_seconds'],
                     current_generation_cpu_seconds=generation['cpu_seconds_this_worker'],
                     generation_attempt=2,
                     reused_historical_compute_charged_again=False, wall_seconds=time.monotonic() - WALL0,
                     memory=limits.memory(), freeze_sha256=sha(HERE / 'FREEZE.json'), gpu_used=False, new_downloads=0)
        save(HERE / 'SUMMARY.json', state)
        done.set()
        print(state.get('decision', state['status']), flush=True)


if __name__ == '__main__':
    main()
