"""Verify frozen Exp28 proposals with the organizer's archived CASMI scorer."""

from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp15'))
from audit_lists import METRIC, PANELS, digest, scorer


def read(path):
    return json.loads(path.read_bytes())


def verify():
    coverage = read(HERE / 'coverage.json')
    assert coverage['protocol_sha'] == digest(HERE / 'PROTOCOL.md')
    for panel, expected in coverage['panels'].items():
        assert expected['blind_sha256'] == digest(HERE / f'{panel}_blind.json')
    metric_sha = digest(METRIC)
    assert metric_sha == 'bf8535f01bf73268a52819b38e7f6b205e37ec127c268e48081b780a10b609dd'
    module = scorer()
    for function in ('canonicalize_smiles_to_ik14', 'heavy_atom_composition'):
        module[function] = lru_cache(None)(module[function])
    findings = {}
    for panel, (replay, source) in PANELS.items():
        expected = coverage['panels'][panel]['paired']
        control = replay / 'replay_ranked.csv'
        assert digest(control) == read(replay / 'replay_audit.json')['final_sha']
        base = pd.read_csv(control, keep_default_na=False, dtype=str).set_index('molecule_id')
        truth = pd.read_json(source / 'labels.json')[['molecule_id', 'smiles']].set_index('molecule_id')
        assert base.index.is_unique and set(base.index) == set(truth.index)

        def rr(mid, frame):
            return module['score'](truth.loc[[mid]].reset_index(), frame.loc[[mid]].reset_index(), 'molecule_id')

        baseline = {mid: rr(mid, base) for mid in base.index}
        findings[panel] = {'base_mrr': float(np.mean(list(baseline.values()))), 'arms': {}}
        for arm, proposals in read(HERE / f'{panel}_blind.json')['arms'].items():
            final = base.copy()
            for mid, proposal in proposals.items():
                keep = [value for value in base.at[mid, 'smiles'].split(';') if value][:24]
                final.at[mid, 'smiles'] = ';'.join([*keep, proposal['smiles']])
            scores = baseline | {mid: rr(mid, final) for mid in proposals}
            rescued = [mid for mid in proposals if baseline[mid] == 0 < scores[mid]]
            lost = sum(baseline[mid] > 0 == scores[mid] for mid in proposals)
            delta = float(np.mean([scores[mid] - old for mid, old in baseline.items()]))
            assert set(rescued) == set(expected[arm]['rescued_ids'])
            assert lost == expected[arm]['lost'] and np.isclose(delta, expected[arm]['delta_mrr'])
            findings[panel]['arms'][arm] = {'changes': len(proposals), 'rescued': len(rescued), 'lost': lost,
                                             'delta_mrr': delta, 'mrr': float(np.mean(list(scores.values())))}
    (HERE / 'official.json').write_text(json.dumps({'metric_sha256': metric_sha, 'panels': findings}, indent=2) + '\n',
                                       encoding='utf-8')


if __name__ == '__main__':
    verify()
