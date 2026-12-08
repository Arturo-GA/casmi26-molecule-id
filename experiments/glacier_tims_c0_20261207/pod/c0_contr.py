"""C0 pod: the contrastive dataset of ms-pred e2fc3a9 (glacier/dataset.py IntenContrDataset) with the protocol's decoy rule.

Only generate_decoys changes (PROTOCOL 5, AC): every decoy is a same-formula structure from our own map, in the format
the repository reads (HDF5, one JSON list [[smiles, inchikey], ...] per formula):
  - pubchem_rate = 1 (the repository uses 0.5 and fills the other half with random mutations);
  - a formula absent from the map gives no decoys (the repository falls back to mutations); the collate and the loss
    already handle entries with zero decoys (contrastive term 0 for them).
Everything else (stereo removal, InChI round trip, uncharged formula as key, sampling with replacement, sanitising,
dropping duplicates, multi-fragment SMILES and the target's own InChIKey) is the repository's code.
Lives in its own module so the spawn-started DataLoader workers can import the class.
"""
import json
import random

import numpy as np
from rdkit import Chem

import ms_pred.common as common
from ms_pred.glacier.dataset import IntenContrDataset


class C0ContrDataset(IntenContrDataset):

    def _decoy_h5(self):
        h5 = self.__dict__.get('_c0_h5')
        if h5 is None:                               # opened lazily inside each worker (h5py handles do not pickle)
            h5 = common.HDF5Dataset(self.pubchem_path)
            self.__dict__['_c0_h5'] = h5
        return h5

    def __getstate__(self):
        st = dict(self.__dict__)
        st.pop('_c0_h5', None)
        return st

    def generate_decoys(self, smi):
        smi = common.rm_stereo(smi)
        mol = common.smi_inchi_round_mol(smi)
        smi = Chem.MolToSmiles(mol)
        inchikey = Chem.MolToInchiKey(mol)
        formula = common.uncharged_formula(mol, mol_type='mol')
        h5obj = self._decoy_h5()
        if formula not in h5obj:
            return []
        smi_inchi_list = json.loads(h5obj.read_str(formula))
        decoy_mols = [Chem.MolFromSmiles(_[0]) for _ in random.choices(smi_inchi_list, k=self.all_decoy_nums)]
        decoy_mols = [common.rm_stereo(m, mol_type='mol') for m in decoy_mols if m is not None]
        decoy_mols = np.array(common.sanitize(decoy_mols))
        if len(decoy_mols) == 0:
            return []
        decoy_inchikeys = np.array([Chem.MolToInchiKey(m) for m in decoy_mols])
        _, unique_inds = np.unique(decoy_inchikeys, return_index=True)
        decoy_smis = []
        for new_mol, new_inchikey in zip(decoy_mols[unique_inds], decoy_inchikeys[unique_inds]):
            new_smi = Chem.MolToSmiles(new_mol)
            if '.' not in new_smi and new_inchikey != inchikey:
                if self.filter_decoys_by_retrieval_inchikey and new_inchikey in self.retrieval_inchikey_filter:
                    continue
                decoy_smis.append(new_smi)
        return decoy_smis
