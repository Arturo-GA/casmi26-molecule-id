"""Check every selective runtime row against the frozen complete-window policy."""

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pandas as pd

from build import EXP, HERE, ROOT, digest, runtime_modules

sys.path.insert(0, str(EXP))
from prepare import BANK, PANELS, REPO, RUN, RUNTIME, blind_queries, load_json
from score_blind import BLIND, canonical

BASE = {
    'rypar': ROOT / 'exp03/base531/results',
    'ciead': ROOT / 'exp03/base531/ciead/results',
    'myco': ROOT / 'exp07/base531/results',
}


def simulate_budget_timeout(runtime):
    """Force a failure in the second batch and preserve the complete first window."""
    parent = runtime['Catalogue'](np.array([100., 200.]), ['CCO', 'CCN'], np.arange(3), None, None)
    choices = {'first': [0], 'second': [1]}
    assert runtime['priority_order'](parent, choices) == ['CCO', 'CCN']
    assert runtime['priority_order'](parent, {'large': [0, 1], 'small': [0]}) == ['CCO', 'CCN']
    peak = [[[47.0], [1.0]]] * 3

    def fake_run(argv, **options):
        source, destination = Path(argv[4]), Path(argv[5])
        if source.name == 'batch_0.json':
            destination.write_text(json.dumps({'CCO': peak}), encoding='utf-8')
        else:
            raise subprocess.TimeoutExpired(argv, options['timeout'])

    saved = {name: runtime[name] for name in ('subprocess', 'WEIGHTS', 'BATCH_SIZE')}
    runtime.update(subprocess=SimpleNamespace(run=fake_run, TimeoutExpired=subprocess.TimeoutExpired,
                                              CalledProcessError=subprocess.CalledProcessError),
                   WEIGHTS={}, BATCH_SIZE=1)
    try:
        with TemporaryDirectory(dir=HERE) as folder:
            profiles, attempted, receipts = runtime['simulations'](['CCO', 'CCN'], Path(folder), Path(folder),
                                                                   'none', monotonic() + 200)
    finally:
        runtime.update(saved)
    assert attempted == {'CCO'} and profiles == {'CCO': peak, 'CCN': None}
    assert receipts[0]['complete'] == 1 and receipts[1]['error'] == 'TimeoutExpired'
    query_scan = [(np.array([47.0]), np.array([1.0]))]
    queries = {'first': (100., {'pos': query_scan}), 'second': (200., {'pos': query_scan})}
    isdb = {mid: {'metric_key': canonical(s), 'smiles': s}
            for mid, s in (('first', 'CCO'), ('second', 'CCN'))}
    status = {}
    head, tail, failed = runtime['vote'](queries, isdb, parent, choices, status, profiles)
    assert head == {'first': 'CCO'} and not tail and failed == {'missing_ce_triplet': 1}
    assert status == {'first': 'agreement', 'second': 'incomplete_fresh_profiles'}


def dry_promote(row, proposed):
    if proposed is None:
        return row
    old = row.split(';')
    keys = [canonical(s) for s in old]
    wanted = canonical(proposed)
    if keys[0] == wanted:
        return row
    lead = old[keys.index(wanted)] if wanted in keys else proposed
    return ';'.join(([lead] + [s for s, k in zip(old, keys, strict=True) if k != wanted])[:25])


def dry_tail(row, groups, representatives):
    head = row.split(';')
    present = {canonical(s) for s in head}
    additions = []
    for group in groups:
        new = [key for key in group if key not in present and key not in additions]
        if len(new) > 3 - len(additions):
            break
        additions.extend(new)
    return ';'.join(head[:25-len(additions)] + [representatives[key] for key in additions])


def test(panel, runtime, freeze, destination):
    source = BASE[panel] / 'replay_ranked.csv'
    audit = load_json(BASE[panel] / 'replay_audit.json')
    if digest(source) != audit['final_sha']:
        raise ValueError('Unverified baseline')
    base = pd.read_csv(source, keep_default_na=False, dtype=str)
    queries, blind = blind_queries(panel)
    if (blind['sha256'] != audit['query_sha'] or not base.molecule_id.is_unique
            or set(base.molecule_id) != set(queries)):
        raise ValueError('Frozen query mismatch')
    frozen = BLIND / panel / 'proposals.json'
    if digest(frozen) != freeze['panels'][panel]['files'][frozen.name]:
        raise ValueError('Unexpected full-window proposals')
    proposals = load_json(frozen)
    expected_head = [dry_promote(raw, proposals.get(mid)) for mid, raw in base.itertuples(index=False)]
    tail_policy = ROOT / 'exp23' / f'{panel}_blind.json'
    tail_freeze = load_json(tail_policy.with_name(f'{panel}_freeze.json'))
    if digest(tail_policy) != tail_freeze['predictions']:
        raise ValueError('Exp23 tail groups changed')
    exp23 = load_json(tail_policy)
    isdb_rank = BLIND / panel / 'isdb_ranked.parquet'
    if digest(isdb_rank) != freeze['panels'][panel]['files'][isdb_rank.name]:
        raise ValueError('ISDB representatives changed')
    representatives = {mid: dict(zip(rows.metric_key, rows.smiles, strict=True))
                       for mid, rows in pd.read_parquet(isdb_rank).groupby('molecule_id')}
    expected_tail = [dry_tail(smiles, exp23[mid]['tail'], representatives.get(mid, {}))
                     for mid, smiles in zip(base.molecule_id, expected_head, strict=True)]
    parent = runtime['metadata'](BANK)
    variants = {name: runtime['choose'](queries, base, parent, ROOT / 'exp01/data', with_tail)
                for name, with_tail in (('head', False), ('head_tail', True))}
    full = load_json(RUN / 'selection.json')[panel]
    wanted = set()
    for _, choices, _, _ in variants.values():
        if any(rows != full[mid] for mid, rows in choices.items()):
            raise ValueError('Selected candidate rows differ from the full-window freeze')
        wanted.update(parent.smiles[row] for rows in choices.values() for row in rows)
    profiles = {}
    simulation = load_json(RUN / 'simulation_receipt.json')
    if digest(RUN / 'simulation_receipt.json') != freeze['simulation_sha256']:
        raise ValueError('Unexpected cached simulation receipt')
    for name, receipt in simulation['batches'].items():
        path = RUN / 'profiles' / name
        if digest(path) != receipt['profiles_sha256']:
            raise ValueError(f'Unexpected profile hash {name}')
        profiles.update({s: v for s, v in load_json(path).items() if s in wanted})
    if set(profiles) != wanted:
        raise ValueError('Missing cached profile in selected windows')
    stats = {}
    for variant, expected in (('head', expected_head), ('head_tail', expected_tail)):
        isdb, choices, status, isdb_ranked = variants[variant]
        selected, tails, failures = runtime['vote'](queries, isdb, parent, choices, status, profiles, isdb_ranked)
        result, changes = runtime['promote'](base, selected, tails)
        if result.smiles.to_list() != expected or not result.molecule_id.equals(base.molecule_id):
            raise ValueError(f'Selective optimization changed the full-window output in {variant}')
        out = destination / f'{panel}_{variant}.csv'
        out.write_bytes(result.to_csv(index=False, lineterminator='\n').encode())
        stats[variant] = dict(rows=len(result), changed=len(changes),
                              changed_head=sum(v['head'] is not None for v in changes.values()),
                              changed_tail=sum(bool(v['tail']) for v in changes.values()),
                              full_candidate_windows=sum(bool(rows) for rows in full.values()),
                              selected_windows=len(choices), candidate_rows=sum(map(len, choices.values())),
                              selected_smiles=len({parent.smiles[row] for rows in choices.values() for row in rows}),
                              statuses=dict(Counter(status.values())), failed_rows=dict(failures),
                              candidate_lists_byte_equal=True, output_sha256=digest(out), source_sha256=digest(source))
    print(panel, json.dumps(stats), flush=True)
    return stats


if __name__ == '__main__':
    parts = sys.argv[1:]
    if not parts or any(panel not in PANELS for panel in parts):
        raise ValueError('Choose one or more known panels')
    sys.path.insert(0, str(RUNTIME))
    namespace = dict(__name__='exp19_packaged_runtime', __file__=str(HERE / 'runtime.py'))
    exec(compile(runtime_modules()['runtime.py'], 'runtime.py', 'exec'), namespace)
    simulate_budget_timeout(namespace)
    selected = load_json(BLIND / 'prediction_freeze.json')
    out = HERE / 'parity'
    out.mkdir(exist_ok=True)
    results = {panel: test(panel, namespace, selected, out) for panel in parts}
    receipt = out / 'receipt.json'
    combined = load_json(receipt) if receipt.is_file() else {}
    (out / 'receipt.json').write_text(json.dumps(combined | results, indent=2) + '\n', encoding='utf-8')
