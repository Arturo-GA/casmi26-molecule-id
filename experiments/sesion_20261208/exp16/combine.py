"""Measure a retrospective composition on complete lists after fixing the operation order."""
import argparse
import json

import pandas as pd

from squares import HERE, ROOT, PANELS, digest, key
from evaluate_rescues import rank, summarize
from formula_gate import BASE


def main(panel):
    folder = HERE / panel
    pairs = pd.read_csv(folder / 'tail3_paired.csv', keep_default_na=False)
    if json.loads((folder / 'tail3.json').read_bytes())['rule_sha'] != digest(HERE / 'COLA.md'):
        raise ValueError('Tail policy changed')
    direct = ROOT / 'exp09/outputs' / panel / 'predictions_blind.json'
    virt = ROOT / 'exp14' / panel / 'proposals.parquet'
    baseline = BASE[panel] / 'replay_ranked.csv'
    original = json.loads((BASE[panel] / 'replay_audit.json').read_bytes())
    sim_receipt = json.loads((direct.parent / 'predictions_manifest.json').read_bytes())
    vt_receipt = json.loads((virt.parent / 'freeze.json').read_bytes())
    if (digest(direct) != sim_receipt['files'][direct.name] or digest(virt) != vt_receipt['proposals']
            or digest(baseline) != original['final_sha'] or original['query_sha'] != sim_receipt['query_sha256']):
        raise ValueError('Invalid frozen source')
    d = {mid: key(s) for mid, s in json.loads(direct.read_bytes()).items()}
    v = pd.read_parquet(virt).query("arm=='real'").set_index('molecule_id').smiles.map(key)
    truth = pd.read_json(PANELS[panel] / 'labels.json').set_index('molecule_id')
    if set(truth.index) != set(pairs.molecule_id) or not pairs.molecule_id.is_unique:
        raise ValueError('Mismatched panel')
    rows = []
    for row in pairs.itertuples(index=False):
        mid = row.molecule_id
        label = truth.at[mid, 'truth_metric_key']
        after_matrix = row.final_keys.split(';') if row.final_keys else []
        if label != row.truth_metric_key or rank(after_matrix, label) != row.final_rank:
            raise ValueError('Tail data do not match labels')
        updated = after_matrix
        if d.get(mid) and d[mid] not in updated:
            updated = updated[:24] + [d[mid]]
        if v.get(mid) and v[mid] not in updated:
            updated = (updated[:4] + [v[mid]] + updated[4:])[:25]
        rows.append(dict(molecule_id=mid, name=truth.at[mid,'name'], original_rank=row.original_rank,
                         matrix_rank=row.final_rank, final_rank=rank(updated, label),
                         insertions=int(row.insertions > 0 or after_matrix != updated)))
    all_pairs = pd.DataFrame(rows)
    metrics = summarize(all_pairs)
    metrics['rescued_ranks'] = dict(all_pairs.loc[all_pairs.original_rank.eq(0) & all_pairs.final_rank.gt(0),
                                                ['name','final_rank']].itertuples(index=False, name=None))
    metrics['lost_names'] = all_pairs.loc[all_pairs.original_rank.gt(0) & all_pairs.final_rank.eq(0), 'name'].tolist()
    all_pairs.to_csv(folder / 'combined_paired.csv', index=False)
    (folder / 'combined_scores.json').write_text(json.dumps(metrics, indent=2))
    print(panel, metrics, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel', choices=PANELS)
    main(p.parse_args().panel)
