"""Label-aware diagnosis of the CASE assembly's topology and block coverage."""

import pandas as pd
from rdkit import Chem

import case


def splits(mol):
    allowed = {'C', 'N', 'O', 'S'}
    for bond in mol.GetBonds():
        if (bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE or
                {bond.GetBeginAtom().GetSymbol(), bond.GetEndAtom().GetSymbol()} - allowed):
            continue
        try:
            a, b = Chem.GetMolFrags(Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=False), asMols=True)
        except ValueError:
            continue
        if min(a.GetNumHeavyAtoms(), b.GetNumHeavyAtoms()) >= 5:
            yield tuple(Chem.MolToSmiles(m, isomericSmiles=False) for m in (a, b))


if __name__ == '__main__':
    base = case.HERE
    assert set(case.read(base / 'final/freeze.json')['panels']) == set(case.PANELS)
    case.RDLogger.DisableLog('rdApp.*')
    _, motifs, rules, library, _ = case.catalogue()
    result = {}
    for panel, (_, source) in case.PANELS.items():
        pred = case.read(base / 'final' / f'{panel}_blind.json')
        paired = pd.read_csv(base / 'final' / f'{panel}_paired.csv')
        scoped = set(paired.loc[paired.before.eq(0), 'molecule_id']) & pred.keys()
        windows = pd.read_csv(case.ROOT / 'exp01/results/novel' / f'{panel}_window_truth.csv').set_index('molecule_id')
        scoped &= set(windows.index[windows[['ice_rank', 'lotus_rank']].isna().all(axis=1)])
        labels = pd.read_json(source / 'labels.json').set_index('molecule_id')
        counts = {'protonated_outside_all_three': len(scoped), 'two_large_blocks': 0, 'both_in_library': 0,
                  'both_in_library_and_activated': 0}
        for mid in sorted(scoped):
            choices = list(splits(Chem.MolFromSmiles(labels.at[mid, 'smiles'])))
            complete = [pair for pair in choices if all(item in library for item in pair)]
            active = {motifs[head] for pattern in pred[mid]['activation']['actual']
                      for head in rules[tuple(map(tuple, pattern))]}
            counts['two_large_blocks'] += bool(choices)
            counts['both_in_library'] += bool(complete)
            counts['both_in_library_and_activated'] += any(set(pair) & active for pair in complete)
        result[panel] = counts
    case.save(base / 'macroatom_oracle.json', result)
