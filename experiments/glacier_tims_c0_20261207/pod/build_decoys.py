"""C0 pod: decoy map for the contrastive stage, in the format ms-pred's IntenContrDataset reads.

    build_decoys.py --decoys in/decoys.parquet --out io/decoys.hdf5

One gzip string per formula, JSON [[smiles, inchikey], ...] (= data/pubchem/pubchem_formulae_inchikey.hdf5), written
with ms_pred.common.HDF5Dataset.write_str. The key is ms-pred's own common.uncharged_formula of each structure, the
same function generate_decoys applies to the training target, so target and decoys meet under one key. The input is
already filtered locally (prepare.py, step 11: same formula as some training identity; no panel molecules, their
scaffolds or Tanimoto >= 0.7 neighbours; no validation identities; no structure of a panel or validation formula).
"""
import argparse
import json
import time

import pandas as pd
from rdkit import Chem, RDLogger

import ms_pred.common as common

RDLogger.DisableLog('rdApp.*')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--decoys', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t0 = time.time()
    d = pd.read_parquet(a.decoys)
    groups, bad = {}, 0
    for smi in d.smiles.values:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            bad += 1
            continue
        try:
            f = common.uncharged_formula(m, mol_type='mol')
            ik = Chem.MolToInchiKey(m)
        except Exception:
            bad += 1
            continue
        groups.setdefault(f, []).append([smi, ik])
    h5 = common.HDF5Dataset(a.out, mode='w')
    for f, lst in groups.items():
        h5.write_str(f, json.dumps(lst))
    h5.close()
    sizes = pd.Series({f: len(v) for f, v in groups.items()})
    rep = dict(structures=int(len(d)), unparsed=bad, formulas=int(len(groups)),
               per_formula_q10_50_90=sizes.quantile([0.1, 0.5, 0.9]).tolist() if len(sizes) else [],
               seconds=round(time.time() - t0, 1))
    print(json.dumps(rep), flush=True)
    with open(a.out + '.json', 'w') as fh:
        json.dump(rep, fh, indent=1)


if __name__ == '__main__':
    main()
