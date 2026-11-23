"""FRIGID-BENCH / MIST as a voter: formula hypotheses per molecule = the distinct formulas of the candidates of its
list. One table per bench (A = R10 lists, B = natural-product panel, C = visible test, E = clean enveda-180 lists).

    .venv/Scripts/python.exe -X utf8 experiments/frigid_bench_20261123/mist_rank_inputs.py
Output: payload/mist_forms_<SET>.parquet (molecule_id, tag, formula); tag = formula. No identities.
"""
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TIMS = ROOT / 'experiments' / 'ice_tims_20261123' / 'payload'
SETS = {'A': TIMS / 'A_sub.csv', 'B': TIMS / 'B_sub.csv', 'C': TIMS / 'C_sub.csv',
        'E': ROOT / 'experiments' / 'ice_ft_own_20261123' / 'payload' / 'E_sub.csv'}


def formula(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    return CalcMolFormula(m).replace('+', '').replace('-', '')


def main():
    for name, path in SETS.items():
        sub = pd.read_csv(path)
        rows = []
        for r in sub.itertuples(index=False):
            fs = []
            for s in str(r.smiles).split(';'):
                f = formula(s)
                if f and f not in fs:
                    fs.append(f)
            rows += [dict(molecule_id=r.molecule_id, tag=f, formula=f) for f in fs]
        d = pd.DataFrame(rows)
        d.to_parquet(HERE / 'payload' / f'mist_forms_{name}.parquet', index=False)
        per = d.groupby('molecule_id').size()
        print(name, '| molecules', sub.molecule_id.nunique(), '| formula rows', len(d), '| formulas per list mean', round(per.mean(), 2),
              '| lists with one formula', int((per == 1).sum()))


if __name__ == '__main__':
    main()
