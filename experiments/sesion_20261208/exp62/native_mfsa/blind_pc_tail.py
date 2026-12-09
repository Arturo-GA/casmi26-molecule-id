"""Replay the separate frozen Exp62 three-slot Atlas arm on PubChem/Full1 lists."""

from pathlib import Path
import sys

import pandas as pd

from blind_pc_fetch import HERE, OUT, ROOT, read, save, sha
from blind_pc_rank import ADDUCT, PROTON, atlas, atlas_cases, names, profiles


def run():
    original = ROOT / 'exp62'
    rank_source = original / 'rank.py'
    assert sha(rank_source) == read(original / 'prediction_freeze.json')['code']
    sys.path.insert(0, str(original))
    from rank import tail

    seal_path = OUT / 'predictions_freeze.json'
    seal = read(seal_path)
    base_path = OUT / 'blind_decisions.json'
    assert sha(base_path) == seal['decisions_sha256']
    base = read(base_path)
    panel = ROOT / 'exp29/blind/casmi_blind_panel.parquet'
    assert sha(panel) == seal['query_sha256']
    scans = pd.read_parquet(panel)
    cases = atlas_cases()
    eligible = read(original / 'cohort.json')['mfsa']
    output = {}
    for mid in sorted(base):
        output[mid] = {config: {} for config in names}
        if mid not in eligible:
            continue
        row, frozen = cases[mid]
        if frozen['state'] != 'complete':
            continue
        bank = profiles(f"{row['formula']}_{row['sign']}")
        cutoff = row['neutral_mass'] + (PROTON if row['sign'] == 'pos' else -PROTON) - 1.5
        for channel, selected in (('real', mid), ('donor', row['donor'])):
            views = scans[scans.molecule_id.eq(selected) & scans.adduct.eq(ADDUCT[row['sign']])]
            scored = atlas.scores(bank, views, cutoff)
            rank = atlas.ranks({ident: value for ident, (value, _) in scored.items()})
            assert rank == frozen[channel]['ranks'] and tail(scored, row['base'], rank) == frozen[channel]['inserted']
            for config in names:
                source = base[mid][config]
                choices = tail(scored, source['base'], rank)
                output[mid][config][channel] = {'atlas_tail': choices, 'atlas_tail_formula_guard':
                                                choices if source['supports_frozen_formula'] else []}
    path = OUT / 'blind_tail.json'
    save(path, output)
    save(OUT / 'tail_freeze.json',
         {'parent_sha256': sha(seal_path), 'code_sha256': sha(Path(__file__)),
          'original_atlas_tail_code_sha256': sha(rank_source), 'decisions_sha256': sha(path)})
    print('Sealed Exp62 three-slot predictions', len(output), sha(path), flush=True)


if __name__ == '__main__':
    run()
