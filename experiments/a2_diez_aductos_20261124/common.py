"""A2(a) shared data loading: NP examples and an enveda-180 contrast sample, true masses and formulas, conventions."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
ROOT = Path(__file__).resolve().parents[2]
TEN = ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+NH4]+', '[M+Na]+', '[M-H2O+H]+', '[M+K]+', '[M-2H2O+H]+', '[M+Cl]-',
       '[M-H2O-H]-']
E_MASS = 0.00054858          # electron mass; hidden test: positive precursors are lower by this (organizer's statement)
COLS = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct', 'ionization_mode', 'precursor_mz']


def _truth(smiles):
    out = {}
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out[s] = (np.nan, None)
            continue
        out[s] = (Descriptors.ExactMolWt(m), rdMolDescriptors.CalcMolFormula(m))
    return out


def load_np():
    df = pq.read_table(ROOT / 'data/train.parquet', columns=COLS,
                       filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    return _finish(df)


def load_e180(n_mol=20000, seed=0):
    df = pq.read_table(ROOT / 'data/train.parquet', columns=COLS, filters=[('ingest_lib', '=', 'enveda-180')]).to_pandas()
    df = df[df.adduct.isin(TEN)]
    keys = df.inchikey14.drop_duplicates()
    if len(keys) > n_mol:
        keys = keys.sample(n_mol, random_state=seed)
    return _finish(df[df.inchikey14.isin(set(keys))].copy())


def _finish(df):
    df = df.reset_index(drop=True)
    t = _truth(df.normalized_smiles.unique())
    df['M'] = df.normalized_smiles.map(lambda s: t[s][0]).astype(float)
    df['formula_true'] = df.normalized_smiles.map(lambda s: t[s][1])
    df['pos'] = df.ionization_mode.eq('positive')
    return df


def with_convention(df, conv):
    """'train': precursors as given; 'hidden': positive precursors minus one electron mass (negative unchanged)."""
    d = df.copy()
    if conv == 'train':
        d['prec'] = d.precursor_mz.astype(float)
    elif conv == 'hidden':
        d['prec'] = d.precursor_mz.astype(float) - np.where(d.pos, E_MASS, 0.0)
    else:
        raise ValueError(conv)
    return d


def subsample_sizes(seed=0):
    """Spectra-per-molecule distribution of the visible test (the hidden test has median 3)."""
    te = pd.read_parquet(ROOT / 'data/test.parquet', columns=['molecule_id'])
    return te.groupby('molecule_id').size().values
