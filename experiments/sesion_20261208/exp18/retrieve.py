"""Query a finished, independent series index by neutral mass and freeze all proposals."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

from build import BUCKETS, HERE, OUT, ROOT, SOURCE
sys.path.insert(0, str(ROOT / 'exp16'))
from squares import assemble, digest, key, PANELS, PROTON


def observations():
    observed, hashes = defaultdict(set), {}
    offsets = {'[M+H]+': PROTON, '[M-H]-': -PROTON, '[M+Na]+': 22.9892207,
               '[M+NH4]+': 18.0338256, '[M+K]+': 38.963158}
    for panel, folder in PANELS.items():
        path = folder / 'blind/casmi_blind_panel.parquet'
        hashes[panel] = digest(path)
        if hashes[panel] != json.loads((path.parent / 'blind_manifest.json').read_bytes())['sha256']:
            raise ValueError('Changed queries')
        scans = pd.read_parquet(path, columns=['molecule_id', 'precursor_mz', 'adduct'])
        for mid, mz, adduct in scans.itertuples(index=False):
            if adduct in offsets and pd.notna(mz):
                observed[mz - offsets[adduct]].add((panel, mid))
    return observed, hashes


def complete_checked(table, masses, observed, rejected):
    # The chemistry module is pinned by the existing index. This retrieval keeps
    # its square rule and abstains on individual products that fail mass balance.
    targets = sorted(observed)
    records = defaultdict(set)
    for core, cells in table.items():
        if len(cells) < 3:
            continue
        rows, cols = defaultdict(set), defaultdict(set)
        for x, y in cells:
            rows[x].add(y)
            cols[y].add(x)
        for (x, y), original in cells.items():
            for x2 in cols[y] - {x}:
                left = cells[x2, y]
                for y2 in rows[x] - {y}:
                    right = cells[x, y2]
                    evidence = tuple(sorted((original, left, right)))
                    if (x2, y2) in cells or len(set(evidence)) != 3:
                        continue
                    inferred = masses[left] + masses[right] - masses[original]
                    lo = bisect_left(targets, inferred / 1.00001)
                    hi = bisect_right(targets, inferred / 0.99999)
                    if lo == hi:
                        continue
                    try:
                        product = assemble(core, x2, y2)
                    except Chem.MolSanitizeException:
                        rejected['sanitization'] += 1
                        continue
                    mol = Chem.MolFromSmiles(product)
                    if mol is None or Chem.GetFormalCharge(mol) or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
                        rejected['invalid_product'] += 1
                        continue
                    measured = Descriptors.ExactMolWt(mol)
                    if abs(inferred - measured) > 1e-5:
                        rejected['nonconserving_mass'] += 1
                        continue
                    for target in targets[lo:hi]:
                        if abs(measured / target - 1) > 1e-5:
                            rejected['outside_exact_window'] += 1
                            continue
                        for query in observed[target]:
                            records[query, product].add(evidence)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    done = OUT / 'complete.json'
    while args.wait and not done.is_file():
        time.sleep(30)
    header_file = OUT / 'manifest.json'
    header = json.loads(header_file.read_bytes())
    certificate = json.loads(done.read_bytes())
    if certificate['manifest_sha'] != digest(header_file) or header['source'] != digest(SOURCE):
        raise ValueError('Changed index source')
    if header['chemistry'] != digest(ROOT / 'exp16/squares.py') or header['protocol'] != digest(HERE / 'PROTOCOL.md'):
        raise ValueError('Changed method')
    checked = []
    for i in range(header['chunks']):
        part = OUT / f'{i:04}'
        rec = json.loads((part / 'receipt.json').read_bytes())
        for name, expected in rec['files'].items():
            if digest(part / name) != expected:
                raise ValueError(f'Changed index fragment {part / name}')
        checked.append(part)
    source = pd.read_parquet(SOURCE, columns=['scorer_key'])
    existing = set(source.scorer_key.dropna())
    selected = pd.read_parquet(SOURCE, columns=['scorer_key', 'n_heavy'])
    selected = selected[selected.n_heavy.between(8, 80)].reset_index(drop=True)
    seeds = pd.concat([pd.read_parquet(p / 'seeds.parquet') for p in checked], ignore_index=True).set_index('sid')
    if not seeds.index.is_unique:
        raise ValueError('Duplicated seed index')
    seeds['metric_key'] = selected.scorer_key.reindex(seeds.index)
    if seeds.metric_key.isna().any() or seeds.groupby('smiles').metric_key.nunique().max() != 1:
        raise ValueError('Invalid source connectivity')
    mass = dict(zip(seeds.smiles, seeds.mass))
    source_key = dict(zip(seeds.smiles, seeds.metric_key))
    if any(len(str(k)) != 14 for k in existing):
        raise ValueError('Unexpected metric key format')
    observed, hashes = observations()
    support = defaultdict(set)
    representatives = {}
    rejected = Counter()
    for bucket in range(BUCKETS):
        name = f'{bucket:02}.parquet'
        rows = pd.concat([pd.read_parquet(p / name) for p in checked if (p / name).exists()], ignore_index=True)
        part = rows[rows.duplicated('core', keep=False)].copy()
        part = part[part.groupby('core').sid.transform('nunique').ge(3)]
        table = defaultdict(dict)
        for core, x, y, sid in part.itertuples(index=False):
            s = seeds.at[sid, 'smiles']
            if table[core].setdefault((x, y), s) != s:
                raise ValueError('Ambiguous chemical square')
        raw = complete_checked(table, mass, observed, rejected)
        for ((panel, mid), product), trios in raw.items():
            k = key(product)
            if not k:
                raise ValueError('Unscorable product')
            if k in existing:
                continue
            for triple in trios:
                three = tuple(sorted(source_key[s] for s in triple))
                if len(set(three)) == 3:
                    q = panel, mid, k
                    support[q].add(three)
                    representatives[q] = min(representatives.get(q, product), product)
        print('Bucket', bucket+1, '/', BUCKETS, 'retained query-candidates', len(support), flush=True)
    for panel in PANELS:
        rows = [(m, k, representatives[p, m, k], len(t)) for (p, m, k), t in sorted(support.items()) if p == panel]
        frame = pd.DataFrame(rows, columns=['molecule_id', 'metric_key', 'smiles', 'supports'])
        folder = HERE / panel
        folder.mkdir(exist_ok=True)
        path = folder / 'predictions.parquet'
        if path.is_file():
            pd.testing.assert_frame_equal(frame, pd.read_parquet(path))
        else:
            frame.to_parquet(path, index=False)
        verify = dict(source_sha=header['source'], index_sha=certificate['manifest_sha'], code_sha=digest(Path(__file__)),
                      protocol_sha=header['protocol'], output_sha=digest(path), blind_sha=hashes[panel],
                      rejected_completions=dict(sorted(rejected.items())))
        (folder / 'freeze.json').write_text(json.dumps(verify, indent=2))
        print(panel, len(frame), 'candidates', frame.molecule_id.nunique(), 'queries', flush=True)


if __name__ == '__main__':
    with rdBase.BlockLogs():
        main()
