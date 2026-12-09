"""Find the missing corner of matched molecular series in spectral retrieval windows."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / 'exp03'), str(ROOT / 'exp11')]
from evaluate_rescues import key
from formula_gate import PANELS, PROTON

H = 'H'
SINGLE = Chem.BondType.SINGLE


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def dummy(graph, root, label):
    atom = Chem.Atom(0)
    atom.SetAtomMapNum(label)
    idx = graph.AddAtom(atom)
    graph.AddBond(root, idx, SINGLE)
    return idx


@lru_cache(maxsize=100000)
def standalone(fragment):
    return Chem.MolToSmiles(Chem.MolFromSmiles(fragment))


def branches(mol):
    for root in mol.GetAtoms():
        i = root.GetIdx()
        if root.GetAtomicNum() != 6 or not root.IsInRing() or root.GetFormalCharge():
            continue
        if root.GetTotalNumHs() > 0:
            yield i, frozenset(), H
        for bond in root.GetBonds():
            if bond.IsInRing() or bond.GetBondType() != SINGLE:
                continue
            j = bond.GetOtherAtomIdx(i)
            pending, part = [j], {j}
            while pending and len(part) <= 12:
                v = pending.pop()
                for atom in mol.GetAtomWithIdx(v).GetNeighbors():
                    n = atom.GetIdx()
                    if n != i and n not in part:
                        part.add(n)
                        pending.append(n)
            if len(part) > 12:
                continue
            graph = Chem.RWMol(mol)
            tag = dummy(graph, j, 1)
            sub = Chem.MolFragmentToSmiles(graph, atomsToUse=sorted(part | {tag}))
            yield i, frozenset(part), standalone(sub)


def placements(smiles):
    mol = Chem.MolFromSmiles(smiles)
    all_atoms = set(range(mol.GetNumAtoms()))
    observed = set()
    for (i, a, x), (j, b, y) in combinations(branches(mol), 2):
        if i == j or i in b or j in a or a & b:
            continue
        retained = all_atoms - a - b
        if len(retained) < max(8, 2 * len(a), 2 * len(b)):
            continue
        graph = Chem.RWMol(mol)
        atoms = sorted(retained | {dummy(graph, i, 1), dummy(graph, j, 2)})
        s1 = standalone(Chem.MolFragmentToSmiles(graph, atomsToUse=atoms))
        graph.GetAtomWithIdx(mol.GetNumAtoms()).SetAtomMapNum(2)
        graph.GetAtomWithIdx(mol.GetNumAtoms() + 1).SetAtomMapNum(1)
        s2 = standalone(Chem.MolFragmentToSmiles(graph, atomsToUse=atoms))
        if s1 <= s2:
            observed.add((s1, x, y))
        if s2 <= s1:
            observed.add((s2, y, x))
    return observed


@lru_cache(maxsize=32768)
def assemble(core, x, y):
    mol = Chem.RWMol(Chem.MolFromSmiles(core))
    for label, part in ((1, x), (2, y)):
        tag = next(a for a in mol.GetAtoms() if a.GetAtomMapNum() == label)
        root = tag.GetNeighbors()[0].GetIdx()
        tag_idx = tag.GetIdx()
        if part != H:
            sub = Chem.MolFromSmiles(part)
            dest = next(a for a in sub.GetAtoms() if a.GetAtomicNum() == 0)
            offset = mol.GetNumAtoms()
            mol.InsertMol(sub)
            mol.AddBond(root, offset + dest.GetNeighbors()[0].GetIdx(), SINGLE)
            mol.RemoveAtom(offset + dest.GetIdx())
        mol.RemoveAtom(tag_idx)
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol)


def index(smiles):
    table = defaultdict(dict)
    masses = {}
    for s in sorted(smiles):
        masses[s] = Descriptors.ExactMolWt(Chem.MolFromSmiles(s))
        for core, x, y in placements(s):
            bucket = table[core]
            old = bucket.setdefault((x, y), s)
            if old != s:
                raise ValueError(f'A fully specified core and branches map to two structures: {old} / {s}')
    return table, masses


def complete(table, masses, observed):
    mass_list = sorted(observed)
    records = defaultdict(set)
    for middle, cells in table.items():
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
                    mass = masses[left] + masses[right] - masses[original]
                    lo = bisect_left(mass_list, mass / (1 + 1e-5))
                    hi = bisect_right(mass_list, mass / (1 - 1e-5))
                    if lo == hi:
                        continue
                    product = assemble(middle, x2, y2)
                    measured = Descriptors.ExactMolWt(Chem.MolFromSmiles(product))
                    if abs(mass - measured) > 1e-5:
                        raise ValueError('Constructed and inferred masses disagree')
                    for mass_key in mass_list[lo:hi]:
                        for mid in observed[mass_key]:
                            records[mid, product].add(evidence)
    return records


def smoke():
    series = ['CCOc1ccc2ccccc2c1', 'COc1ccc2ccccc2c1', 'CCOc1ccc2ccc(F)cc2c1']
    s = {canonical(v) for v in series}
    expected = canonical('COc1ccc2ccc(F)cc2c1')
    obs = {Descriptors.ExactMolWt(Chem.MolFromSmiles(expected)): {'q'}}
    table, masses = index(s)
    for core, cells in table.items():
        for (x, y), orig in cells.items():
            if assemble(core, x, y) != orig:
                raise ValueError('Reconstruction of seed failed')
    assert ('q', expected) in complete(table, masses, obs)


def predict(panel):
    panel_dir = PANELS[panel]
    blind = panel_dir / 'blind/casmi_blind_panel.parquet'
    blind_manifest = json.loads((panel_dir / 'blind/blind_manifest.json').read_bytes())
    inputs = {blind.name: digest(blind)}
    if inputs[blind.name] != blind_manifest['sha256']:
        raise ValueError('Blind spectra changed')
    observed = defaultdict(set)
    scans = pd.read_parquet(blind)
    offsets = {'[M+H]+': PROTON, '[M-H]-': -PROTON, '[M+Na]+': 22.9892207,
               '[M+NH4]+': 18.0338256, '[M+K]+': 38.963158}
    for mid, mz, adduct in scans[['molecule_id', 'precursor_mz', 'adduct']].itertuples(index=False):
        if adduct in offsets and pd.notna(mz):
            observed[mz - offsets[adduct]].add(mid)
    seeds = set()
    for engine in ('ice', 'lotus'):
        path = ROOT / 'exp01/results/novel' / f'{panel}_{engine}_ranked.parquet'
        data = pd.read_parquet(path)
        positive = data[data.score.gt(0)]
        ranks = positive.groupby('molecule_id').score.rank(ascending=False, method='max')
        seeds.update(positive.loc[ranks.le(25), 'smiles'])
        inputs[path.name] = digest(path)
    seeds = {v for s in seeds if (v := canonical(s))}
    print(panel, 'indexing', len(seeds), flush=True)
    table, masses = index(seeds)
    print(panel, 'cores', len(table), flush=True)
    records = complete(table, masses, observed)
    dedup = defaultdict(set)
    representative = {}
    for (mid, s), supports in sorted(records.items()):
        k = key(s)
        if not k:
            raise ValueError('Unscorable generated structure')
        dedup[mid, k].update(supports)
        representative.setdefault((mid, k), s)
    rows = [(mid, k, representative[mid, k], len(supports)) for (mid, k), supports in sorted(dedup.items())]
    out = HERE / panel
    out.mkdir(exist_ok=True)
    prediction = out / 'predictions.parquet'
    frame = pd.DataFrame(rows, columns=['molecule_id', 'metric_key', 'smiles', 'supports'])
    if prediction.is_file():
        pd.testing.assert_frame_equal(frame, pd.read_parquet(prediction))
    else:
        frame.to_parquet(prediction, index=False)
    receipt = dict(inputs=inputs, seeds=len(seeds), cores=len(table), proposed=len(frame),
                   active=frame.molecule_id.nunique(), code_sha=digest(Path(__file__)),
                   protocol_sha=digest(HERE / 'PROTOCOL.md'), output_sha=digest(prediction))
    (out / 'freeze.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(panel, receipt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=['smoke', *PANELS])
    name = parser.parse_args().panel
    with rdBase.BlockLogs():
        smoke()
        if name != 'smoke':
            predict(name)
