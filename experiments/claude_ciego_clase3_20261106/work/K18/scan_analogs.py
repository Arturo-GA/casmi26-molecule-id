"""Scan the train analog index (tools/analog_index) for structural families relevant to K18.
Prints top-16 peaks (relative intensity) of [M+H]+ spectra of identities matching SMARTS patterns.
Usage: python -I scan_analogs.py <pattern_name|all> [max_ids]
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

D = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
ids = pd.read_parquet(D / 'identities.parquet')
man = json.loads((D / 'manifest.json').read_text())
inv_lib = {v: k for k, v in man['libs'].items()}
ident = np.load(D / 'ident.npy', mmap_mode='r')
adduct = np.load(D / 'adduct.npy', mmap_mode='r')
lib = np.load(D / 'lib.npy', mmap_mode='r')
prec = np.load(D / 'prec.npy', mmap_mode='r')
MZ = np.load(D / 'mz.npy', mmap_mode='r')
W = np.load(D / 'w.npy', mmap_mode='r')

PATTERNS = {
    # N-acyl alpha-amino acid ethyl esters, C6 amino acid (any branching), secondary amide
    'acyl_aa6_oet': '[CX3](=O)[NX3H1][CX4]([#6])C(=O)OCC',
    'pent4ynoyl': 'C#CCCC(=O)[NX3]',
    'pentadienoyl': 'C=CC=CC(=O)[NX3]',
    'pent2ynoyl': 'CCC#CC(=O)[NX3]',
    'pent3ynoyl': 'CC#CCC(=O)[NX3]',
    'cyclobutenecarbonyl': 'O=C([NX3])C1=CCC1',
    'methylenecyclopropanecarbonyl': 'O=C([NX3])C1CC1=C',
    'bicyclobutane': 'O=C([NX3])C12CC1C2',
    'butynoyl_any': '[CH3,CH2,CH1]C#C[CX3](=O)[NX3]',
    'furfurylamine_sec': 'c1ccoc1[CH2][NX3H1][CX4]',
    'aminocyclopentenone': 'O=C1CCC(N)=C1',
    'tleu_oet': 'CCOC(=O)[CH1](N)C(C)(C)C',
    'amevAL_oet': 'CCOC(=O)[CX4](C)(N)[CH1](C)C',
    'deg_oet': 'CCOC(=O)[CX4](CC)(CC)N',
    'leu_oet': 'CCOC(=O)[CH1](N)[CH2][CH1](C)C',
    'ile_oet': 'CCOC(=O)[CH1](N)[CH1](C)CC',
    'nle_oet': 'CCOC(=O)[CH1](N)CCCC',
    'deg_oet_strict': '[CH3][CH2]OC(=O)[CX4;!R]([CH2;!R][CH3])([CH2;!R][CH3])[NX3H1]C=O',
    'ile_oet_strict': '[CH3][CH2]OC(=O)[CH1;!R]([NX3H1]C=O)[CH1;!R]([CH3])[CH2;!R][CH3]',
    'leu_oet_strict': '[CH3][CH2]OC(=O)[CH1;!R]([NX3H1]C=O)[CH2;!R][CH1;!R]([CH3])[CH3]',
    'nle_oet_strict': '[CH3][CH2]OC(=O)[CH1;!R]([NX3H1]C=O)[CH2;!R][CH2;!R][CH2;!R][CH3]',
    'amenva_oet_strict': '[CH3][CH2]OC(=O)[CX4;!R]([CH3])([CH2;!R][CH2;!R][CH3])[NX3H1]C=O',
    'tleu_any_ester': 'O=C(O[CX4])[CH1;!R]([NX3H1]C=O)C([CH3])([CH3])[CH3]',
    'amevAL_any_ester': 'O=C(O[CX4])[CX4;!R]([CH3])([NX3H1]C=O)[CH1;!R]([CH3])[CH3]',
    'aminoester_c8_any': '[CH3][CH2]OC(=O)[CX4;!R]([NX3H1][CX3](=O)[#6])',
    'small_acyl_c5h5o': '[NX3][CX3](=O)[C;!$(C=O)]',
    'ntbu_gly_ester': '[CH3]C([CH3])([CH3])[NX3]([CX3]=O)[CH2]C(=O)O[CX4]',
    'ntbu_tert_amide_ch2': '[CH3]C([CH3])([CH3])[NX3]([CX3](=O)[#6])[CH2;!R]',
    'nalkyl_gly_ester': '[CX4;!R][NX3]([CX3](=O)[#6])[CH2]C(=O)O[CH2][CH3]',
    'nbu_gly_ester': '[CH3][CH2][CH2][CH2][NX3]([CX3]=O)[CH2]C(=O)O[CX4]',
    'nibu_gly_ester': '[CH3][CH1]([CH3])[CH2][NX3]([CX3]=O)[CH2]C(=O)O[CX4]',
    'nsbu_gly_ester': '[CH3][CH2][CH1]([CH3])[NX3]([CX3]=O)[CH2]C(=O)O[CX4]',
}

def spectra_for(idx_list, max_rows=3):
    sel = np.flatnonzero(np.isin(np.asarray(ident), np.asarray(idx_list)) & (np.asarray(adduct) == 0))
    return sel

MOLS = None
def mols():
    global MOLS
    if MOLS is None:
        cache = Path(__file__).with_name('mols_cache.npy')
        MOLS = []
        # cheap prefilter: only molecules with N and O and mass < 700
        for i, (smi, mm) in enumerate(zip(ids.smiles, ids.mono_mass)):
            if mm > 700 or 'N' not in smi.upper() or 'O' not in smi.upper():
                MOLS.append(None); continue
            MOLS.append(Chem.MolFromSmiles(smi))
    return MOLS

def show(name, max_ids=12):
    patt = Chem.MolFromSmarts(PATTERNS[name])
    hits = [i for i, m in enumerate(mols()) if m is not None and m.HasSubstructMatch(patt)]
    print(f'== {name}: {len(hits)} identities')
    if not hits:
        return
    sel = spectra_for(hits)
    byid = {}
    for r in sel:
        byid.setdefault(int(ident[r]), []).append(r)
    for i in hits[:max_ids]:
        r = ids.iloc[i]
        rows = byid.get(i, [])
        print(f'-- {r.formula} M={r.mono_mass:.4f} {r.smiles}  nspec[M+H]={len(rows)}')
        for row in rows[:2]:
            mz = np.asarray(MZ[row], float); w = np.asarray(W[row], float) ** 2
            keep = mz > 0
            mz, w = mz[keep], w[keep]
            if len(w):
                w = w / w.max()
            order = np.argsort(-w)
            pk = ' '.join(f'{mz[k]:.4f}:{w[k]:.2f}' for k in order)
            print(f'   lib={inv_lib.get(int(lib[row]))} prec={float(prec[row]):.4f} | {pk}')

if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    mx = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    names = list(PATTERNS) if which == 'all' else which.split(',')
    for n in names:
        show(n, mx)
