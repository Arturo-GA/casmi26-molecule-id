"""Score a frozen library of virtual fourth corners against the external panel."""
import argparse
import json
from pathlib import Path

import pandas as pd

from squares import HERE, ROOT, PANELS, digest
from evaluate_rescues import evaluate, summarize
from formula_gate import BASE


def score(panel):
    dest = HERE / panel
    frozen = json.loads((dest / 'freeze.json').read_bytes())
    path = dest / 'predictions.parquet'
    if (digest(path) != frozen['output_sha'] or digest(HERE / 'PROTOCOL.md') != frozen['protocol_sha']
            or digest(HERE / 'squares.py') != frozen['code_sha']):
        raise ValueError('Predictions or protocol changed')
    data = pd.read_parquet(path)
    if data.duplicated(['molecule_id', 'metric_key']).any():
        raise ValueError('Repeated proposal')
    truth = pd.read_json(PANELS[panel] / 'labels.json').set_index('molecule_id')
    corpus = pd.read_csv(ROOT / 'exp01/results/novel' / f'{panel}_window_truth.csv').set_index('molecule_id')
    if set(truth.index) != set(corpus.index) or not set(data.molecule_id).issubset(truth.index):
        raise ValueError('Mismatched external panel')
    missing = set(corpus.index[corpus[['ice_rank', 'lotus_rank']].isna().all(axis=1)])
    data['rank_high'] = data.groupby('molecule_id').supports.rank(method='max', ascending=False)
    exact = data[data.metric_key.eq(data.molecule_id.map(truth.truth_metric_key))].copy()
    exact['name'] = exact.molecule_id.map(truth.name)
    exact['outside_both'] = exact.molecule_id.isin(missing)
    exact.to_csv(dest / 'exact.csv', index=False)
    seeds = data[data.rank_high.eq(1)].copy()
    seeds['arm'], seeds['rank'] = 'squares', 1
    counts = data.groupby('molecule_id').metric_key.size().reindex(truth.index, fill_value=0)
    out = dict(n=len(truth), active=int(counts.gt(0).sum()), candidates=int(counts.sum()),
               median_candidates=float(counts.median()), exact=len(exact), outside=len(missing),
               exact_outside=exact.loc[exact.outside_both, 'name'].to_list(),
               unique_leader_calls=len(seeds), exact_unique_leaders=int(exact.rank_high.eq(1).sum()))
    replay = BASE[panel] / 'replay_ranked.csv'
    receipt = replay.parent / 'replay_audit.json'
    if replay.is_file() and receipt.is_file():
        audit = json.loads(receipt.read_bytes())
        if digest(replay) != audit['final_sha'] or audit['query_sha'] != frozen['inputs']['casmi_blind_panel.parquet']:
            raise ValueError('Mismatched replay')
        ranked = pd.read_csv(replay, keep_default_na=False)
        paired = evaluate(truth.reset_index(), ranked, seeds, ['squares'])
        paired = paired[paired.rule.eq('tail')].copy()
        paired.to_csv(dest / 'tail_paired.csv', index=False)
        out['tail'] = summarize(paired)
        absent = set(paired.loc[paired.original_rank.eq(0), 'molecule_id'])
        out['exact_among_base_misses'] = exact.loc[exact.molecule_id.isin(absent), 'name'].tolist()
        out['tail_rescued'] = paired.loc[paired.original_rank.eq(0) & paired.final_rank.gt(0),
                                        'molecule_id'].map(truth.name).tolist()
    (dest / 'scores.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(panel, json.dumps(out), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel', choices=PANELS)
    score(p.parse_args().panel)
