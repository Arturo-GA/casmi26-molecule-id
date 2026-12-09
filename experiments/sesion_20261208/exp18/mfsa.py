"""Apply the already fixed external series index to an independently acquired novelty cohort."""
import argparse
import json
import sys
import time

import pandas as pd

import retrieve
from build import HERE, OUT, SOURCE
from squares import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    panel = HERE / 'mfsa_panel'
    required = [panel / 'blind/blind_manifest.json', OUT / 'complete.json']
    while args.wait and not all(path.is_file() for path in required):
        time.sleep(30)
    retrieve.PANELS = {'mfsa': panel}
    sys.argv = [sys.argv[0]]
    retrieve.main()
    predicted = HERE / 'mfsa/predictions.parquet'
    stamp = json.loads((predicted.parent / 'freeze.json').read_bytes())
    if stamp['output_sha'] != digest(predicted):
        raise ValueError('MFSA output changed')
    label_path = panel / 'labels.json'
    while args.wait and not label_path.is_file():
        time.sleep(15)
    labels = pd.read_json(label_path).set_index('molecule_id')
    data = pd.read_parquet(predicted)
    existing = set(pd.read_parquet(SOURCE, columns=['scorer_key']).scorer_key)
    if len(labels) != 3 or not labels.index.is_unique or not set(data.molecule_id).issubset(labels.index):
        raise ValueError('MFSA cohort mismatch')
    data['rank_high'] = data.groupby('molecule_id').supports.rank(ascending=False, method='max')
    data['rank_low'] = data.groupby('molecule_id').supports.rank(ascending=False, method='min')
    counts = data.groupby('molecule_id').size()
    correct = data[data.metric_key.eq(data.molecule_id.map(labels.truth_metric_key))].set_index('molecule_id')
    results = []
    for mid, row in labels.iterrows():
        ranks = [int(correct.at[mid,c]) for c in ['rank_low','rank_high']] if mid in correct.index else None
        results.append(dict(molecule_id=mid, name=row['name'], in_library=row.truth_metric_key in existing,
                            candidates=int(counts.get(mid,0)), exact_rank=ranks))
    report = dict(n=len(results), exact=len(correct), labels_sha=digest(label_path), rule_sha=digest(HERE/'MFSA.md'),
                  query_sha=stamp['blind_sha'], proposals_sha=stamp['output_sha'], results=results)
    (predicted.parent / 'scores.json').write_text(json.dumps(report, indent=2))
    print('MFSA', report, flush=True)


if __name__ == '__main__':
    main()
