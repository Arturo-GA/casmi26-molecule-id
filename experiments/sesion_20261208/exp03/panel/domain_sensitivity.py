"""Describe the organizer mass range and alkali annotations before comparing external replays."""
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PANELS = {'rypar': HERE, 'ciead': HERE/'ciead', 'myco': ROOT/'exp07/myco_panel'}


def main():
    results = {}
    for panel, folder in PANELS.items():
        labels = pd.read_json(folder/'labels.json')
        records = []
        for mid,s in labels[['molecule_id','smiles']].itertuples(index=False):
            mol = Chem.MolFromSmiles(s)
            mass = Descriptors.ExactMolWt(mol)
            alkali = any(a.GetAtomicNum() in {3,11,19,37,55} for a in mol.GetAtoms())
            records.append(dict(molecule_id=mid,mass=mass,inside_host_range=157<=mass<=1159,has_alkali=alkali,
                                host_mass_no_alkali=157<=mass<=1159 and not alkali))
        data = pd.DataFrame(records)
        out = ROOT/'exp03/results/domain_sensitivity'
        out.mkdir(exist_ok=True)
        data.to_csv(out/f'{panel}.csv',index=False)
        results[panel] = dict(all=len(data),below_157=int(data.mass.lt(157).sum()),above_1159=int(data.mass.gt(1159).sum()),
                              with_alkali=int(data.has_alkali.sum()),within_mass_no_alkali=int(data.host_mass_no_alkali.sum()))
    (out/'summary.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results),flush=True)


if __name__ == '__main__':
    main()
