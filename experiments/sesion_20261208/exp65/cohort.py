"""Fix the public cohort using only scan metadata and query hashes."""

from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PANELS = {'rypar': 'exp03/panel', 'ciead': 'exp03/panel/ciead', 'myco': 'exp07/myco_panel', 'mfsa': 'exp29'}
PROTON = 1.007276466621
OFFSETS = {'[M+H]+': PROTON, '[M-H]-': -PROTON}
SEED = 'exp65-mine-cohort-v1'
LIMIT = 8


def digest(path):
    with Path(path).open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def dump(path, value):
    data = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n'
    path.write_text(data, encoding='utf-8')


def read(path):
    return json.loads(path.read_bytes())


def entries(panel):
    path = ROOT / PANELS[panel] / 'blind/casmi_blind_panel.parquet'
    scans = pd.read_parquet(path, columns=['molecule_id', 'spectrum_id', 'precursor_mz', 'adduct'])
    groups = {}
    for mid, variants in scans.groupby('molecule_id'):
        options = []
        for adduct, rows in variants.groupby('adduct'):
            if adduct not in OFFSETS or not np.isfinite(rows.precursor_mz).all():
                continue
            precursor = float(rows.precursor_mz.median())
            mass = precursor - OFFSETS[adduct]
            options.append({'panel': panel, 'id': mid, 'adduct': adduct, 'precursor': precursor,
                            'mass': mass, 'views': sorted(rows.spectrum_id)})
        if options:
            groups[mid] = options
    return path, scans.molecule_id.nunique(), groups


def choose(options):
    return min(options, key=lambda s: (s['adduct'] != '[M+H]+', s['adduct']))


def donor(row, groups):
    valid = [other for mid, options in groups.items() for other in options
             if mid != row['id'] and other['adduct'] == row['adduct']
             and 0.03 <= abs(other['mass'] - row['mass']) <= 75]
    if not valid:
        return None
    chosen = min(valid, key=lambda o: (abs(o['mass'] - row['mass']), o['id']))
    return {name: chosen[name] for name in ('id', 'adduct', 'precursor', 'mass', 'views')}


def main():
    primary, audit = [], {}
    for panel in PANELS:
        path, total, groups = entries(panel)
        eligible = []
        for options in groups.values():
            options = [o for o in options if 120 <= o['mass'] <= 700]
            if options:
                row = choose(options)
                row['hash'] = sha256(f'{SEED}|{panel}|{row["id"]}'.encode()).hexdigest()
                eligible.append(row)
        selected = sorted(eligible, key=lambda r: (r['hash'], r['id']))[:LIMIT]
        for row in selected:
            row['donor'] = donor(row, groups)
        audit[panel] = dict(path=path.relative_to(ROOT).as_posix(), sha256=digest(path), panel_size=total,
                            eligible=len(eligible), selected=len(selected), adducts=dict(Counter(r['adduct'] for r in selected)))
        primary.extend(selected)
    dump(HERE / 'cohort.json', dict(seed=SEED, limit_per_panel=LIMIT, panels=audit, rows=primary))
    print(audit, flush=True)


if __name__ == '__main__':
    main()
