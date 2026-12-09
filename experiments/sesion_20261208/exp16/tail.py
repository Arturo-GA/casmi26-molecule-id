"""Apply the earlier three-slot, tie-preserving tail policy to the frozen series candidates."""
import argparse
import json

import pandas as pd

from squares import HERE, ROOT, PANELS, digest
from evaluate_rescues import evaluate, summarize
from formula_gate import BASE


def score(panel):
    folder = HERE / panel
    path = folder / 'predictions.parquet'
    prior = json.loads((folder / 'freeze.json').read_bytes())
    audit = json.loads((BASE[panel] / 'replay_audit.json').read_bytes())
    baseline = BASE[panel] / 'replay_ranked.csv'
    if (prior['output_sha'] != digest(path) or audit['final_sha'] != digest(baseline)
            or prior['inputs']['casmi_blind_panel.parquet'] != audit['query_sha']):
        raise ValueError('Input changed')
    candidates = pd.read_parquet(path)
    candidates['arm'] = 'support'
    candidates['rank'] = candidates.groupby('molecule_id').supports.rank(method='min', ascending=False)
    truth = pd.read_json(PANELS[panel] / 'labels.json')
    base = pd.read_csv(baseline, keep_default_na=False)
    paired = evaluate(truth, base, candidates, ['support'])
    pairs = paired[paired.rule.eq('tail')].copy()
    pairs.to_csv(folder / 'tail3_paired.csv', index=False)
    result = summarize(pairs)
    names = truth.set_index('molecule_id').name
    result['rescued_names'] = pairs.loc[pairs.original_rank.eq(0) & pairs.final_rank.gt(0),
                                       'molecule_id'].map(names).tolist()
    result['lost_names'] = pairs.loc[pairs.original_rank.gt(0) & pairs.final_rank.eq(0),
                                    'molecule_id'].map(names).tolist()
    result['rule_sha'] = digest(HERE / 'COLA.md')
    (folder / 'tail3.json').write_text(json.dumps(result, indent=2))
    print(panel, result, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel', choices=PANELS)
    score(p.parse_args().panel)
