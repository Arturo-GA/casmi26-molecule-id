"""Seal the same MINE intervention on the latest available baseline lists."""

import gzip
import json
from pathlib import Path
import re

from cohort import HERE, ROOT, digest, dump, read
from score import one_place, mass_place


def main():
    mine = HERE / 'freeze.json'
    source = read(mine)
    newer = ROOT / 'exp64/blind.json'
    exp64 = newer.with_name('freeze.json')
    wider = ROOT / 'exp62/native_mfsa/blind_pubchem/blind_decisions.json'
    exp62 = wider.with_name('predictions_freeze.json')
    assert digest(newer) == read(exp64)['blind']
    assert digest(wider) == read(exp62)['decisions_sha256']
    lists = read(newer)
    mfsa = read(wider)
    output = {}
    for name,expected in sorted(source['outputs'].items()):
        path = HERE / 'ranked' / name
        assert digest(path) == expected
        data = json.loads(gzip.decompress(path.read_bytes()))
        panel,mid = data['case']['panel'],data['case']['id']
        if panel == 'mfsa':
            if mid not in mfsa:
                continue
            control = mfsa[mid]['all_pubchem_and_main_pool']['base']
        else:
            control = lists[panel][mid]['actual']['frnet_ice_tail']
        present = set(control)
        assert len(control) <= 25 and all(re.fullmatch('[A-Z]{14}', key) for key in present)
        decisions = {}
        for arm in ('cfm','donor_cfm','mass'):
            ordered = data['rankings'][arm]
            decisions[arm] = mass_place(ordered, present) if arm == 'mass' else one_place(ordered, present)
        output[name] = dict(base=control, choices=decisions)
    sources = [mine, newer, exp64, wider, exp62, Path(__file__)]
    dump(HERE / 'current_freeze.json', {'inputs': {p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
                                       'decisions': output})


if __name__ == '__main__':
    main()
