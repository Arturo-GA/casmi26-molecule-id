"""Freeze model inputs from a curated roster; development truth is never read."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import time
CPU0, WALL0 = time.process_time(), time.monotonic()
import collections
import functools
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / 'data'
FEATURE_CPU_LIMIT = 1100.0
sys.path.insert(0, str(ROOT / 'experiments/pubchem_membership_20261116'))
import check_membership as limits
from fragments import describe, observations, MAX_FRAGMENTS


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def load_rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def guard():
    if time.process_time() - CPU0 >= FEATURE_CPU_LIMIT - 20:
        raise TimeoutError('Fixed feature preparation CPU budget approached')
    limits.memory()


@functools.lru_cache(maxsize=4096)
def inventory(smiles):
    guard()
    return describe(smiles)


def feature(smiles, spectra, key, domain):
    item = inventory(smiles)
    x = np.zeros((MAX_FRAGMENTS, 76), np.float16)
    mask = np.zeros(MAX_FRAGMENTS, bool)
    perm = np.arange(MAX_FRAGMENTS, dtype=np.int16)
    diagnostics = {'status': item['status'], 'valid_views': 0, 'zero_spectral_support': True,
                   'context_permutation_changed': False}
    if item['status'] != 'OK':
        return x, mask, perm, diagnostics
    obs, views = observations(item, spectra)
    mask = item['mask'].copy() if views else np.zeros(MAX_FRAGMENTS, bool)
    x[:, :32], x[:, 32:64], x[:, 64:] = item['fcontext'], item['ccontext'], obs
    positions = np.flatnonzero(mask)
    if len(positions) > 1:
        seed = hashlib.sha256(('FSG01|' + domain + '|' + key).encode()).digest()
        shift = 1 + int.from_bytes(seed[:8], 'little') % (len(positions) - 1)
        perm[positions] = np.roll(positions, shift)
    assert np.array_equal(np.sort(perm), np.arange(MAX_FRAGMENTS))
    assert np.array_equal(mask[perm], mask)
    diagnostics.update(valid_views=views, zero_spectral_support=not bool((obs[:, :10] > 0).any()),
                       context_permutation_changed=bool((x[:, 32:64] != x[perm, 32:64]).any()),
                       inventory_censored=item['inventory_censored'],
                       cut_enumeration_censored=item['cut_enumeration_censored'])
    return x, mask, perm, diagnostics


def main():
    global FEATURE_CPU_LIMIT
    controls = limits.resource_limits()
    assert not (HERE / 'FEATURE_FREEZE.json').exists(), 'Preserve prior preparation attempt'
    sources = {name: DATA / name for name in ('curated_train.jsonl', 'dev_queries.jsonl',
               'dev_pool.jsonl', 'dev_groups.json')}
    pins = {name: sha(path) for name, path in sources.items()}
    curation = json.loads((HERE / 'CURATION_SUMMARY.json').read_text(encoding='utf-8'))
    assert curation['status'].startswith('COMPLETE'), 'Curator must finish before feature construction'
    curator_manifest_path = DATA / 'curation_manifest.json'
    assert sha(curator_manifest_path) == curation['curation_manifest_sha256']
    curator_manifest = json.loads(curator_manifest_path.read_text(encoding='utf-8'))
    curator_state = (HERE / curator_manifest['state_directory']).resolve()
    assert curator_state.is_relative_to(DATA.resolve())
    curator_receipt_path = curator_state / 'CURATION_LAUNCH.json'
    curator_receipt = json.loads(curator_receipt_path.read_text(encoding='utf-8'))
    assert curator_receipt['exit_code'] == 0 and not curator_receipt['stop_reason']
    curation_cpu = float(curator_receipt['total_cpu_seconds'])
    assert 0 < curation_cpu <= 800
    FEATURE_CPU_LIMIT = min(1100.0, 1800.0 - curation_cpu - 100.0)
    assert FEATURE_CPU_LIMIT >= 300
    assert curation['dev_pool_input_rows'] == 30743
    expected_dev_rows = int(curation['dev_pool_output_candidates'])
    assert 0 < expected_dev_rows <= 30743
    freeze = dict(before_values=True, inputs=pins, code_sha256=sha(__file__),
                  fragments_sha256=sha(HERE / 'fragments.py'),
                  curation_summary_sha256=sha(HERE / 'CURATION_SUMMARY.json'),
                  protocol_sha256=sha(ROOT / 'docs/REANUDACION_CIENTIFICA_20261117.txt'),
                  cpu_limit_seconds=FEATURE_CPU_LIMIT, resource_controls=controls, development_truth_read=False,
                  curation_cpu_seconds_including_prior_attempts=curation_cpu,
                  curation_launch_receipt_sha256=sha(curator_receipt_path),
                  global_preparation_cpu_cap_seconds=1800, cpu_reserved_for_audit_seconds=100,
                  development_input_rows=30743, development_rows_after_metric_deduplication=expected_dev_rows,
                  negative_policy='Four other fit identities: exact formula first, then absolute neutral mass difference, then SHA256.',
                  train_negatives_from_curated_fit_only=True, dtype='float16', fragment_slots=64,
                  feature_order='Fcontext32,Ccontext32,observations12',
                  permutation='Deterministic nonzero cyclic shift of valid C slots within each candidate; padded slots fixed.')
    save(HERE / 'FEATURE_FREEZE.json', freeze)
    train = load_rows(sources['curated_train.jsonl'])
    queries = {r['id']: r for r in load_rows(sources['dev_queries.jsonl'])}
    pool = {r['id']: r for r in load_rows(sources['dev_pool.jsonl'])}
    families = json.loads(sources['dev_groups.json'].read_text(encoding='utf-8'))
    assert len(queries) == len(pool) == len(families) == 301 and set(queries) == set(pool) == set(families)
    assert len({r['key'] for r in train}) == len(train)
    eligible = []
    preparation_counts = collections.Counter()
    for r in train:
        guard(); inv = inventory(r['smiles'])
        if inv['status'] != 'OK':
            preparation_counts['fit_unsupported_' + inv['status']] += 1
            continue
        _, views = observations(inv, r['spectra'])
        if not views:
            preparation_counts['fit_no_valid_Hplus_views'] += 1
            continue
        mol = Chem.MolFromSmiles(r['smiles'])
        r = dict(r, formula=rdMolDescriptors.CalcMolFormula(mol), neutral_mass=inv['parent_mass'])
        eligible.append(r)
    assert len(eligible) >= 300, 'Insufficient supported fitting identities; no resampling'
    eligible.sort(key=lambda r: r['id'])
    masses = np.asarray([r['neutral_mass'] for r in eligible], np.float64)
    formulas = np.asarray([r['formula'] for r in eligible])
    tie = np.asarray([hashlib.sha256(('FSG01-negative|' + r['key']).encode()).hexdigest() for r in eligible])
    fit_rows = []
    hard_counts = []
    for i, r in enumerate(eligible):
        guard()
        order = np.lexsort((tie, np.abs(masses - masses[i]), formulas != formulas[i]))
        negatives = [int(j) for j in order if int(j) != i][:4]
        assert len(negatives) == 4
        hard_counts.append(sum(formulas[j] == formulas[i] for j in negatives))
        for j in [i] + negatives:
            fit_rows.append((i, j, j == i))
    dev_rows = []
    query_ids = sorted(queries)
    for qi, qid in enumerate(query_ids):
        candidates = sorted(pool[qid]['candidates'], key=lambda c: (c['baseline_rank'], c['key']))
        assert len({c['key'] for c in candidates}) == len(candidates), 'Frozen pool must have unique metric keys'
        for candidate in candidates:
            dev_rows.append((qi, qid, candidate))
    assert len(dev_rows) == expected_dev_rows, 'Do not silently alter the curator-frozen candidate pool'
    paths = {}
    counters = {}
    for domain, rows in (('train', fit_rows), ('dev', dev_rows)):
        guard()
        n = len(rows)
        matrix = np.lib.format.open_memmap(DATA / (domain + '_X.npy'), mode='w+', dtype=np.float16,
                                          shape=(n, MAX_FRAGMENTS, 76))
        masks = np.zeros((n, MAX_FRAGMENTS), bool)
        permutations = np.zeros((n, MAX_FRAGMENTS), np.int16)
        qindices = np.zeros(n, np.int32); group_ids = np.zeros(n, np.int32)
        labels = np.zeros(n, bool)
        count = collections.Counter()
        row_map = DATA / (domain + '_feature_rows.jsonl')
        with row_map.open('x', encoding='utf-8', buffering=1) as out:
            for row_index, row in enumerate(rows):
                guard()
                if domain == 'train':
                    qi, ci, positive = row
                    query, candidate = eligible[qi], eligible[ci]
                    qid = query['id']; spectra = query['spectra']; group_ids[row_index] = qi
                    labels[row_index] = positive
                    mapping = dict(row=row_index, query=qid, candidate_key=candidate['key'], positive=positive)
                else:
                    qi, qid, candidate = row
                    spectra = queries[qid]['spectra']; group_ids[row_index] = int(families[qid])
                    mapping = dict(row=row_index, query=qid, candidate_key=candidate['key'],
                                   baseline_rank=candidate['baseline_rank'])
                x, mask, perm, diag = feature(candidate['smiles'], spectra, candidate['key'], domain)
                matrix[row_index] = x; masks[row_index] = mask; permutations[row_index] = perm
                qindices[row_index] = qi
                count['rows'] += 1; count['status_' + diag['status']] += 1
                for key in ('zero_spectral_support', 'context_permutation_changed',
                            'inventory_censored', 'cut_enumeration_censored'):
                    count[key] += bool(diag.get(key, False))
                mapping.update(valid_views=diag['valid_views'], zero_spectral_support=diag['zero_spectral_support'])
                out.write(json.dumps(mapping, separators=(',', ':')) + '\n')
                if (row_index + 1) % 1000 == 0:
                    progress = dict(domain=domain, rows=row_index + 1, total_rows=n,
                                    cpu_seconds=time.process_time() - CPU0)
                    save(HERE / 'FEATURE_PROGRESS.json', progress); print(json.dumps(progress), flush=True)
        matrix.flush(); guard()
        bundle = DATA / (domain + '_features.npz')
        np.savez_compressed(bundle, X=matrix, mask=masks, perm=permutations,
                            row_id=np.arange(n, dtype=np.int64), query_id=qindices, family_id=group_ids)
        if domain == 'train':
            target = DATA / 'train_targets.npz'
            np.savez_compressed(target, y=labels, group=qindices, identity=qindices)
            paths['train_targets'] = dict(path=target.relative_to(HERE).as_posix(), sha256=sha(target))
        paths[domain + '_features'] = dict(path=bundle.relative_to(HERE).as_posix(), sha256=sha(bundle))
        counters[domain] = dict(count)
        del matrix
    guard()
    for name, path in sources.items():
        assert sha(path) == pins[name]
    assert sha(__file__) == freeze['code_sha256'] and sha(HERE / 'fragments.py') == freeze['fragments_sha256']
    manifest = dict(**paths, seed=20261117, steps=512, batch_groups=32, learning_rate=1e-3,
                    weight_decay=1e-4, prior_gpu_wall_seconds=26.188,
                    permutation_gate=dict(status='REQUIRES_PREFIT_ENCODER_CHECK', min_identities=50,
                                          min_groups=20, tolerance=1e-7),
                    feature_freeze_sha256=sha(HERE / 'FEATURE_FREEZE.json'), development_labels_read=False)
    save(DATA / 'trainer_manifest.json', manifest)
    result = dict(status='COMPLETE_FEATURES_NO_MODEL_SCORES', fit_proposed=len(train), fit_eligible=len(eligible),
                  development_identities=301, development_candidate_rows=len(dev_rows),
                  same_formula_negative_count_histogram=dict(collections.Counter(map(str, hard_counts))),
                  preparation_counts=dict(preparation_counts), counters=counters,
                  cpu_seconds=time.process_time() - CPU0, wall_seconds=time.monotonic() - WALL0,
                  memory=limits.memory(), controls=controls, inputs=pins, outputs=paths,
                  manifest_sha256=sha(DATA / 'trainer_manifest.json'), development_truth_read=False,
                  gpu_hours=0, cloud_usd=0)
    save(HERE / 'FEATURE_SUMMARY.json', result); print(json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        save(HERE / 'FEATURE_STOPPED.json', dict(status='TECHNICAL_OR_CPU_INCOMPLETE_NO_TRAINING',
             error_type=type(error).__name__, cpu_seconds=time.process_time() - CPU0,
             wall_seconds=time.monotonic() - WALL0, private_partial_outputs_retained=True))
        print(json.dumps({'status': 'STOPPED', 'error_type': type(error).__name__}), flush=True)
        raise SystemExit(1)
