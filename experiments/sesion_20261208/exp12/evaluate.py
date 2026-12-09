"""Measure the coverage ceiling of frozen structural edits before allocating ranking work."""
import argparse
import json

import pandas as pd

from rings import HERE, ROOT, sha

SOURCES = {
    'rypar':('exp03/panel','exp03/results/rypar_0531'),
    'ciead':('exp03/panel/ciead','exp03/results/ciead_0531'),
    'myco':('exp07/myco_panel','exp07/results/myco_0531'),
}


def score(name):
    panel, replay = (ROOT/p for p in SOURCES[name])
    # Only predictions use the simulator ranks. Identities enter here for evaluation.
    dest = HERE/'predictions'/f'{name}.parquet'
    receipt = json.loads(dest.with_suffix('.json').read_bytes())
    if sha(dest) != receipt['output_sha256']:
        raise ValueError('Changed blind predictions')
    proposals = pd.read_parquet(dest)
    labels = pd.read_json(panel/'labels.json').set_index('molecule_id')
    exact = proposals[proposals.metric_key.eq(proposals.molecule_id.map(labels.truth_metric_key))].copy()
    counts = proposals.groupby('molecule_id').metric_key.nunique().reindex(labels.index,fill_value=0)
    inside = pd.read_csv(ROOT/'exp01/results/novel'/f'{name}_window_truth.csv').set_index('molecule_id')
    missed_sim = set(inside.index[inside[['ice_rank','lotus_rank']].isna().all(axis=1)])
    hit = set(exact.molecule_id)
    out = HERE/'results'
    out.mkdir(exist_ok=True)
    exact.to_csv(out/f'{name}_exact.csv',index=False)
    coverage = dict(queries=len(labels),active=int(counts.gt(0).sum()),total_proposed=int(counts.sum()),
                    median_proposed=float(counts.median()),p90_proposed=float(counts.quantile(.90)),
                    largest_list=int(counts.max()),exact_any=len(hit),outside_sim_windows=len(missed_sim),
                    exact_outside_sim_windows=sorted(hit & missed_sim),vs_base=None)
    baseline = replay/'base_and_simulator_ranks.csv'
    if baseline.exists():
        ranks = pd.read_csv(baseline).set_index('molecule_id').final_rank
        if set(ranks.index) != set(labels.index):
            raise ValueError('Mismatched base panel')
        missed = set(ranks.index[ranks.eq(0)])
        coverage['vs_base'] = dict(missed=len(missed),retrievable_before_ranking=sorted(hit & missed),
                                   retrievable_outside_both_windows=sorted(hit & missed & missed_sim))
    (out/f'{name}.json').write_text(json.dumps(coverage,indent=2),encoding='utf-8')
    print(name,json.dumps(coverage),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=SOURCES)
    score(p.parse_args().panel)
