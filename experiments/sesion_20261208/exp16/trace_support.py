"""Trace every precursor of the exact structures after a blind series run has been scored."""
import argparse
from collections import defaultdict
import json

import pandas as pd
from rdkit import rdBase

from squares import HERE, ROOT, PANELS, PROTON, canonical, complete, digest, index, key


def main(panel):
    out = HERE / panel
    stamp = json.loads((out / 'freeze.json').read_bytes())
    expected = out / 'predictions.parquet'
    if digest(expected) != stamp['output_sha']:
        raise ValueError('Unverified predictions')
    seeds = defaultdict(list)
    for engine in ['ice', 'lotus']:
        path = ROOT / 'exp01/results/novel' / f'{panel}_{engine}_ranked.parquet'
        if digest(path) != stamp['inputs'][path.name]:
            raise ValueError('Changed retrievals')
        data = pd.read_parquet(path)
        good = data[data.score.gt(0)].copy()
        good['tie_rank'] = good.groupby('molecule_id').score.rank(ascending=False, method='max')
        for row in good[good.tie_rank.le(25)].itertuples():
            s = canonical(row.smiles)
            if s:
                seeds[s].append((engine, row.molecule_id, int(row.tie_rank)))
    blind = PANELS[panel] / 'blind/casmi_blind_panel.parquet'
    if digest(blind) != stamp['inputs'][blind.name]:
        raise ValueError('Changed spectra')
    observed = defaultdict(set)
    offsets = {'[M+H]+': PROTON, '[M-H]-': -PROTON, '[M+Na]+': 22.9892207,
               '[M+NH4]+': 18.0338256, '[M+K]+': 38.963158}
    for mid, mz, adduct in pd.read_parquet(blind, columns=['molecule_id','precursor_mz','adduct']).itertuples(index=False):
        if adduct in offsets and pd.notna(mz):
            observed[mz - offsets[adduct]].add(mid)
    table, masses = index(seeds)
    result = complete(table, masses, observed)
    dedup = defaultdict(set)
    for (mid, s), supports in result.items():
        dedup[mid, key(s)].update(supports)
    saved = pd.read_parquet(expected)
    if {(mid, k): len(v) for (mid,k), v in dedup.items()} != saved.set_index(['molecule_id','metric_key']).supports.to_dict():
        raise ValueError('Reconstructed supporting triples differ')
    exact = pd.read_csv(out / 'exact.csv')
    report = []
    for row in exact.itertuples():
        triples = []
        unique = set()
        for trio in sorted(dedup[row.molecule_id, row.metric_key]):
            ids = tuple(sorted(key(s) for s in trio))
            if len(set(ids)) == 3:
                unique.add(ids)
            triples.append([dict(smiles=s, metric_key=key(s), measured_query_sources=seeds[s]) for s in trio])
        report.append(dict(molecule_id=row.molecule_id, name=row.name, metric_key=row.metric_key,
                           supports=len(triples), distinct_official_chemical_triples=len(unique), triples=triples))
    (out / 'lineage.json').write_text(json.dumps(report, indent=2))
    print([(r['name'], r['distinct_official_chemical_triples']) for r in report], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel', choices=PANELS)
    with rdBase.BlockLogs():
        main(p.parse_args().panel)
