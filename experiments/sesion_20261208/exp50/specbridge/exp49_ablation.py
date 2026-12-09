"""Add the sealed SpecBridge vote to the unchanged Exp49 top-ten policy."""

from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd

from evaluate import measure, rank
from pilot import HERE, PANELS, RECORD, ROOT, SCORES, digest, read, write


EXP49 = ROOT/'exp49'
sys.path.insert(0, str(EXP49))
from ensemble import FAMILIES, policy


def vote_table(scores):
    votes = {}
    for key, score in scores:
        worst_rank = sum(other >= score - 1e-7 for _, other in scores)
        if 0 < worst_rank <= 10 and score > 0:
            votes[key] = np.log(11 / worst_rank) / np.log(11)
    return votes


def blind():
    if digest(SCORES) != read(RECORD)['score_sha256']:
        raise ValueError('Frozen SpecBridge scores changed')
    certificate = read(EXP49/'feature_freeze.json')
    scored = read(SCORES)
    frozen = {}
    sources = {}
    for panel in PANELS:
        feat = EXP49/f'{panel}_features.parquet'
        lists = EXP49/f'{panel}_lists.json'
        expected = certificate['panels'][panel]
        if digest(feat) != expected['output'] or digest(lists) != expected['lists']:
            raise ValueError('Frozen Exp49 features changed')
        sources[panel] = dict(features=digest(feat), lists=digest(lists))
        native = read(lists)
        arms = {}
        for mid, group in pd.read_parquet(feat).groupby('molecule_id', sort=True):
            keys = group.metric_key.tolist()
            ranks = group.native_rank.to_numpy()
            prior = np.where(ranks > 0, np.log(26/np.maximum(ranks, 1)), 0.)
            # Match the frozen Exp49 BLAS operation and its original summation exactly.
            features = np.column_stack([prior, group[FAMILIES].to_numpy()])
            utilities = features @ np.array([1.] + [.7]*len(FAMILIES))
            v = {name: vote_table(scored[panel][name].get(mid, [])) for name in ('actual', 'donor')}
            q = SimpleNamespace(native=native[mid], ranks=ranks, keys=keys)
            record = dict(fixed=policy(q, utilities))
            for name, values in v.items():
                extra = np.array([values.get(key, 0.) for key in keys])
                record[name] = policy(q, utilities + .7 * extra)
                replacement = utilities + .7 * (extra - group.dreams.to_numpy()) if mid in scored[panel][name] else utilities
                record[f'replace_dreams_{name}'] = policy(q, replacement)
                record[f'{name}_omitted'] = sum(key not in keys for key in values)
            arms[mid] = record
        frozen[panel] = arms
    path = HERE/'exp49_blind_lists.json'
    write(path, frozen)
    write(HERE/'exp49_freeze.json', dict(ranks=digest(path), sources=sources, score_sha=digest(SCORES),
                                        script=digest(HERE/'exp49_ablation.py'), original_policy=digest(EXP49/'ensemble.py')))


def evaluate():
    path = HERE/'exp49_blind_lists.json'
    receipt = read(HERE/'exp49_freeze.json')
    if digest(path) != receipt['ranks']:
        raise ValueError('Unverified augmented ranks')
    frozen = read(path)
    published = pd.read_csv(EXP49/'paired.csv')
    reports = {}
    for panel, (folder, _) in PANELS.items():
        labels = {row['molecule_id']: row['truth_metric_key'] for row in read(folder/'labels.json')}
        values = frozen[panel]
        source = published.loc[published.panel.eq(panel)&published.arm.eq('fixed')].set_index('mid').final_rank
        base = {mid: rank(v['fixed'], labels[mid]) for mid, v in values.items()}
        if any((base[mid] or 0) != source.at[mid] for mid in base):
            raise ValueError(f'Original Exp49 fixed-policy rank mismatch on {panel}')
        report = {}
        for arm in ('actual', 'donor', 'replace_dreams_actual', 'replace_dreams_donor'):
            new = [rank(v[arm], labels[mid]) for mid, v in values.items()]
            report[arm] = dict(**measure(list(base.values()), new), changed=sum(v[arm] != v['fixed'] for v in values.values()),
                               altered_heads=sum(v[arm][:1] != v['fixed'][:1] for v in values.values()))
        report['omitted'] = {arm: sum(v[f'{arm}_omitted'] for v in values.values()) for arm in ('actual', 'donor')}
        reports[panel] = report
        print(panel, report, flush=True)
    write(HERE/'exp49_results.json', dict(panels=reports, freeze_sha=digest(HERE/'exp49_freeze.json')))


if __name__ == '__main__':
    blind()
    evaluate()
