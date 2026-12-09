"""Retain one source-ranked candidate that was displaced by the main fusion."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import pandas as pd
from rdkit import rdBase

from coverage_trace import PANELS, ROOT, load_json, sha256
from reserve_shared import ranked

sys.path.insert(0, str(ROOT / 'exp03'))
from evaluate_rescues import evaluate, summarize


MYCO = ROOT / 'exp07/myco_panel', ROOT / 'exp07/base531/results', 51
SOURCES = {'pubchem': 'pc', 'engine2': 'smiles'}
ASSESSMENTS = {**PANELS, 'myco': MYCO}


def predict(baseline, stages, key):
    records = []
    for mid, smiles in baseline[['molecule_id', 'smiles']].itertuples(index=False, name=None):
        final = ranked(smiles.split(';'), key)
        before = ranked(stages['prefusion'][mid], key)
        overflow = ranked(stages['fusion_overflow'][mid], key)
        displaced = (before.keys() & overflow.keys()) - final.keys()
        if not displaced:
            continue
        for source, field in SOURCES.items():
            candidates = ranked(stages[source].get(mid, {}).get(field, []), key)
            retained = next((identity for identity in candidates if identity in displaced), None)
            if retained:
                source_rank, candidate = candidates[retained]
                records.append((mid, source, 1, candidate, source_rank, before[retained][0], overflow[retained][0]))
    return pd.DataFrame(records, columns=['molecule_id', 'arm', 'rank', 'smiles', 'source_rank', 'prefusion_rank', 'overflow_rank'])


def score(paneldir, baseline, predictions, known):
    labels = pd.read_json(paneldir / 'labels.json')
    outcome = evaluate(labels, baseline, predictions, SOURCES)
    outcome = outcome.loc[outcome.rule.eq('tail')].copy()
    outcome['known_at_design'] = outcome.molecule_id.isin(known)
    outcome['name'] = outcome.molecule_id.map(labels.set_index('molecule_id').name)
    groups = {}
    for name, group in outcome.groupby('arm'):
        groups[name] = {part: summarize(subset) for part, subset in (
            ('all', group), ('known_at_design', group[group.known_at_design]),
            ('other_queries', group[~group.known_at_design])) if len(subset)}
        groups[name]['rescued_names'] = group.loc[group.original_rank.eq(0) & group.final_rank.gt(0), 'name'].tolist()
        groups[name]['lost_names'] = group.loc[group.original_rank.gt(0) & group.final_rank.eq(0), 'name'].tolist()
    return outcome, groups


def run(panel, directory, replay, n, key, known):
    paths = {name: replay / name for name in ('replay_ranked.csv', 'replay_audit.json',
                                             'e004_candidate_inputs.json', 'e004_verification.json')}
    if any(not path.is_file() for path in paths.values()):
        return {'status': 'missing_inputs', 'files': [name for name, path in paths.items() if not path.is_file()]}
    ranked_path, query_path = paths['replay_ranked.csv'], directory / 'blind/casmi_blind_panel.parquet'
    e004 = paths['e004_candidate_inputs.json']
    receipt = load_json(paths['replay_audit.json'])
    if sha256(ranked_path) != receipt['final_sha'] or sha256(query_path) != receipt['query_sha']:
        raise ValueError(f'Replay receipt mismatch for {panel}')
    if load_json(paths['e004_verification.json'])['hashes'][e004.name] != sha256(e004):
        raise ValueError(f'Export receipt mismatch for {panel}')
    baseline = pd.read_csv(ranked_path, keep_default_na=False, dtype=str)
    if len(baseline) != n or len(set(baseline.molecule_id)) != n:
        raise ValueError(f'Invalid full panel for {panel}')
    stages = load_json(e004)
    if any(set(stages[stage]) != set(baseline.molecule_id) for stage in (*SOURCES, 'prefusion', 'fusion_overflow')):
        raise ValueError(f'Incomplete pre-fusion evidence for {panel}')

    output = ROOT / 'research_wide' / panel
    output.mkdir(exist_ok=True)
    proposed = output / 'fusion_reservation_predictions.csv'
    predictions = predict(baseline, stages, key)
    predictions.to_csv(proposed, index=False)
    verified = pd.read_csv(proposed, keep_default_na=False, dtype={'molecule_id': str, 'smiles': str})
    paired, stats = score(directory, baseline, verified, known)
    paired.to_csv(output / 'fusion_reservation_paired.csv', index=False)
    return {'status': 'evaluated', 'query_sha': receipt['query_sha'], 'baseline_sha': receipt['final_sha'],
            'candidate_source_sha': sha256(e004), 'proposals_sha': sha256(proposed), 'arms': stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical-repo', required=True, type=Path)
    parser.add_argument('--known-ciead', nargs='*', default=[])
    parser.add_argument('--panel', choices=ASSESSMENTS)
    args = parser.parse_args()
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Use the official metric environment')
    sys.path.insert(0, str(args.historical_repo / 'tools'))
    from metric_key import metric_key

    key = lru_cache(None)(metric_key)
    output = ROOT / 'research_wide/fusion_reservation_summary.json'
    result = load_json(output) if args.panel and output.is_file() else {}
    chosen = [args.panel] if args.panel else ASSESSMENTS
    for panel in chosen:
        directory, replay, n = ASSESSMENTS[panel]
        known = set(args.known_ciead) if panel == 'ciead' else set()
        result[panel] = run(panel, directory, replay, n, key, known)
        print(panel, json.dumps(result[panel]), flush=True)
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
